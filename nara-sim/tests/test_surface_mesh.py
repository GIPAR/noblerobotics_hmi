import math,os,sys,unittest,tempfile,copy
from pathlib import Path
from unittest import mock
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src/smartwheelchair/scripts'))
from nara_surface_mesh import SurfaceMesh

def test_surface_view_has_only_same_frame_measured_markers_and_session_identity():
 from types import SimpleNamespace
 from threading import RLock
 from nara_mapping import RGBDMap
 from nara_rgbd_mapping import MappingService
 from nara_semantic_memory import SemanticMemory

 service=MappingService.__new__(MappingService)
 service.lock=RLock();service.generation=1;service.surface=SurfaceMesh();service.slam_poses={}
 service.persistence_status={'map_id':'first-map','localization':'current_session'}
 service.map=RGBDMap();service.memory=SemanticMemory()
 rgb,depth,k,tf=SurfaceTests().frame()
 service.surface.add(rgb,depth,k,tf,'map',1.)
 def item(identifier, state, frame='map', measured=True):
  obj=dict(id=identifier,label='Cadeira',x=1.,y=2.,z=.4,frame_id=frame,semantic_status=state)
  if measured:obj['instance_evidence']=[{'bounds_3d':[[0,0,0],[1,2,.8]],'points':[[0,0,0]]}]
  return obj
 service.map.objects=[item('object-1','multi_view_supported'),item('object-2','vlm_proposal'),
                      item('object-3','human_rejected'),item('object-4','vlm_proposal','old'),
                      item('object-5','vlm_proposal',measured=False)]
 service.memory.regions=[dict(id='region-1',name='Sala',x=1.,y=2.,frame_id='map',keyframe_ids=['view-1'])]
 view=service.surface_snapshot(annotations=True)
 assert view['map_id']=='first-map' and view['frame_id']=='map'
 assert [(a['id'],a['kind']) for a in view['annotations']]==[
  ('region-1','room'),('object-1','supported'),('object-2','hypothesis')]
 assert view['annotations'][1]['top_z']==.8
 assert 'instance_evidence' not in view['annotations'][1]
 # Simulate a reset while assembling the mesh from its archived patches.
 before=service.surface
 def interrupted(poses):
  with service.lock:
   service.surface=SurfaceMesh();service.generation+=1;service.persistence_status={'map_id':'next-map'}
  return {'version':'old','frame_id':'map','vertices':[]}
 service.surface=SimpleNamespace(snapshot=interrupted)
 assert service.surface_snapshot(annotations=True) is None
 assert service.surface is not before

class SurfaceTests(unittest.TestCase):
 def frame(self):return np.zeros((48,64,3),np.uint8),np.ones((48,64)),np.array([[100.,0,32],[0,100.,24],[0,0,1]]),np.eye(4)
 def test_only_measured_connected_surface_and_depth_gap_remains_open(self):
  rgb,depth,k,t=self.frame();depth[:,28:36]=np.nan;m=SurfaceMesh(stride=4);m.add(rgb,depth,k,t,'map',1.)
  d=m.snapshot();v=np.asarray(d['vertices']);self.assertGreater(len(d['triangles']),0)
  self.assertTrue(np.isfinite(v).all());self.assertTrue(np.allclose(v[:,2],1.))
  for tri in d['triangles']:self.assertFalse(v[tri,0].min()<-.04 and v[tri,0].max()>.04)
 def test_bounds_persistence_and_slam_rebase(self):
  rgb,depth,k,t=self.frame();m=SurfaceMesh(max_patches=2,stride=4)
  anchor={'id':3,'pose':{'x':0.,'y':0.,'yaw':0.}}
  self.assertTrue(m.add(rgb,depth,k,t,'map',1.,anchor));self.assertFalse(m.add(rgb,depth,k,t,'map',2.,anchor))
  before=np.asarray(m.snapshot()['vertices']);after=np.asarray(m.snapshot({3:{'x':2.,'y':1.,'yaw':0.}})['vertices'])
  self.assertTrue(np.allclose(after-before,[2,1,0]))
  for x in (1.,2.):t=t.copy();t[0,3]=x;m.add(rgb,depth,k,t,'map',x+2,anchor)
  self.assertEqual(m.snapshot()['patches'],2)
  n=SurfaceMesh();n.restore(m.persist());self.assertEqual(n.snapshot()['vertices'],m.snapshot()['vertices'])
 def test_discontinuous_depth_does_not_bridge_object_to_wall(self):
  rgb,depth,k,t=self.frame();depth[:,32:]=4;m=SurfaceMesh(stride=4);m.add(rgb,depth,k,t,'map',1.)
  d=m.snapshot();v=np.asarray(d['vertices'])
  for tri in d['triangles']:self.assertLess(np.ptp(v[tri,2]),.1)
 def test_archive_keeps_old_views_after_hot_cache_eviction_and_process_restart(self):
  rgb,depth,k,t=self.frame()
  with tempfile.TemporaryDirectory() as folder:
   m=SurfaceMesh(max_patches=2,stride=4,archive_dir=folder)
   for x in (0.,1.,2.,3.):
    tf=t.copy();tf[0,3]=x;self.assertTrue(m.add(rgb,depth,k,tf,'map',x+1))
   data=m.snapshot();self.assertEqual(len(m.patches),2);self.assertEqual(data['patches'],4)
   self.assertLess(min(p[0] for p in data['vertices']),0.)
   saved=copy.deepcopy(m.persist());n=SurfaceMesh(max_patches=2,archive_dir=folder);n.restore(saved)
   self.assertEqual(n.snapshot()['vertices'],data['vertices']);self.assertEqual(n.snapshot()['patches'],4)
   self.assertTrue(n.snapshot()['archived'])
 def test_preview_samples_measured_faces_from_all_retained_views(self):
  rgb,depth,k,t=self.frame()
  with tempfile.TemporaryDirectory() as folder:
   m=SurfaceMesh(max_patches=1,stride=4,archive_dir=folder)
   for x in (0.,2.,4.):
    tf=t.copy();tf[0,3]=x;m.add(rgb,depth,k,tf,'map',x+1)
   full=m.snapshot();small=m.snapshot(max_triangles=24)
   self.assertEqual(len(small['triangles']),24);self.assertTrue(small['preview_simplified'])
   vertices=np.asarray(small['vertices']);self.assertLess(vertices[:,0].min(),0.);self.assertGreater(vertices[:,0].max(),4.)
   for tri in small['triangles']:self.assertLess(np.ptp(vertices[tri,0]),.1)
   self.assertGreater(full['total_triangles'],len(small['triangles']))
 def test_slam_correction_invalidates_preview_without_a_new_camera_frame(self):
  rgb,depth,k,t=self.frame();m=SurfaceMesh(stride=4);m.add(rgb,depth,k,t,'map',1.,{'id':3,'pose':{'x':0.,'y':0.,'yaw':0.}})
  before=m.snapshot();after=m.snapshot({3:{'x':2.,'y':0.,'yaw':0.}})
  self.assertNotEqual(before['version'],after['version']);self.assertTrue(np.allclose(np.asarray(after['vertices'])-before['vertices'],[2,0,0]))
  self.assertIs(after,m.snapshot({3:{'x':2.,'y':0.,'yaw':0.}}))
 def test_storage_quota_is_explicit_and_never_deletes_previous_surfaces(self):
  rgb,depth,k,t=self.frame()
  with tempfile.TemporaryDirectory() as folder:
   m=SurfaceMesh(stride=4,archive_dir=folder);m.add(rgb,depth,k,t,'map',1.)
   m.max_storage_bytes=m.storage_bytes
   tf=t.copy();tf[0,3]=2.;self.assertFalse(m.add(rgb,depth,k,tf,'map',2.))
   self.assertTrue(m.snapshot()['storage_full']);self.assertEqual(m.snapshot()['patches'],1)
 def test_migrating_the_same_legacy_window_does_not_duplicate_archive(self):
  rgb,depth,k,t=self.frame();legacy=SurfaceMesh(stride=4);legacy.add(rgb,depth,k,t,'map',1.)
  with tempfile.TemporaryDirectory() as folder:
   for _ in range(2):
    n=SurfaceMesh(archive_dir=folder);n.restore(copy.deepcopy(legacy.persist()));self.assertEqual(n.snapshot()['patches'],1)
 def test_corrupt_archive_is_reported_without_replacing_it_or_crashing_control_initialization(self):
  rgb,depth,k,t=self.frame()
  with tempfile.TemporaryDirectory() as folder:
   path=Path(folder)/'index.json';path.write_text('invalid-json')
   m=SurfaceMesh(archive_dir=folder);self.assertFalse(m.add(rgb,depth,k,t,'map',1.))
   self.assertTrue(m.snapshot()['archive_error']);self.assertEqual(path.read_text(),'invalid-json')
 def test_snapshot_includes_patch_ranges_and_elevation_bounds(self):
  rgb,depth,k,t=self.frame()
  empty=SurfaceMesh(stride=4).snapshot()
  self.assertEqual(empty['vertex_count'],0)
  self.assertIsNone(empty['elevation_bounds'])
  self.assertEqual(empty['patch_ranges'],[])
  m=SurfaceMesh(stride=4)
  anchor={'id':7,'pose':{'x':0.,'y':0.,'yaw':0.}}
  self.assertTrue(m.add(rgb,depth,k,t,'map',10.,anchor))
  tf2=t.copy();tf2[0,3]=1.5;tf2[2,3]=.5
  self.assertTrue(m.add(rgb,depth,k,tf2,'map',20.,None))
  snap=m.snapshot({7:{'x':1.,'y':0.,'yaw':0.}})
  self.assertEqual(snap['vertex_count'],len(snap['vertices']))
  self.assertEqual(len(snap['patch_ranges']),2)
  self.assertEqual(sum(p['vertex_count'] for p in snap['patch_ranges']),snap['vertex_count'])
  self.assertTrue(snap['patch_ranges'][0]['anchored'])
  self.assertTrue(snap['patch_ranges'][0]['rebased'])
  self.assertFalse(snap['patch_ranges'][1]['anchored'])
  self.assertEqual(snap['elevation_bounds'],[1.0,1.5])
 def test_export_ply_ascii_structure_and_color_modes(self):
  from nara_surface_mesh import format_ascii_ply
  rgb,depth,k,t=self.frame();rgb[:,:,0]=40;rgb[:,:,1]=180;rgb[:,:,2]=140
  m=SurfaceMesh(stride=4)
  anchor={'id':2,'pose':{'x':0.,'y':0.,'yaw':0.}}
  self.assertTrue(m.add(rgb,depth,k,t,'map',1.,anchor))
  tf2=t.copy();tf2[0,3]=1.2;tf2[2,3]=0.8
  self.assertTrue(m.add(rgb,depth,k,tf2,'map',2.,None))
  snap=m.snapshot({2:{'x':.5,'y':0.,'yaw':0.}})
  for mode in ('rgb','elevation','confidence'):
   ply=m.export_ply(poses={2:{'x':.5,'y':0.,'yaw':0.}},color_mode=mode)
   lines=ply.strip().splitlines()
   self.assertEqual(lines[0],'ply')
   self.assertEqual(lines[1],'format ascii 1.0')
   self.assertIn(f'comment color_mode {mode}',lines)
   self.assertIn('comment watertight false',lines)
   self.assertIn(f"element vertex {snap['vertex_count']}",lines)
   self.assertIn(f"element face {len(snap['triangles'])}",lines)
   header_end=lines.index('end_header')
   vert_lines=lines[header_end+1:header_end+1+snap['vertex_count']]
   face_lines=lines[header_end+1+snap['vertex_count']:]
   self.assertEqual(len(vert_lines),snap['vertex_count'])
   self.assertEqual(len(face_lines),len(snap['triangles']))
   for row in vert_lines[:10]:
    parts=row.split()
    self.assertEqual(len(parts),6)
    for channel in parts[3:]:
     self.assertTrue(0<=int(channel)<=255)
   for row in face_lines[:10]:
    parts=row.split()
    self.assertEqual(parts[0],'3')
    for idx in parts[1:]:
     self.assertTrue(0<=int(idx)<snap['vertex_count'])
  with self.assertRaises(ValueError):
   format_ascii_ply(snap,color_mode='invalid')
 def test_export_ply_empty_mesh_and_max_triangles_budget(self):
  empty_ply=SurfaceMesh(stride=4).export_ply()
  self.assertIn('element vertex 0',empty_ply)
  self.assertIn('element face 0',empty_ply)
  rgb,depth,k,t=self.frame();m=SurfaceMesh(stride=4);m.add(rgb,depth,k,t,'map',1.)
  capped=m.export_ply(max_triangles=12,color_mode='elevation')
  self.assertIn('element face 12',capped)
  self.assertEqual(m.export_ascii_ply(max_triangles=12,color_mode='elevation'),capped)
 def _edge_coherence(self,snap):
  tris=np.asarray(snap['triangles'],dtype=np.int64).reshape(-1,3)
  verts=np.asarray(snap['vertices'],dtype=float)
  self.assertGreater(len(tris),0)
  n_v=len(verts)
  edges=np.vstack((np.sort(tris[:,[0,1]],axis=1),np.sort(tris[:,[1,2]],axis=1),np.sort(tris[:,[2,0]],axis=1)))
  keys=edges[:,0]*(n_v+1)+edges[:,1]
  uniq,counts=np.unique(keys,return_counts=True)
  shared=uniq[counts>=2]
  is_shared=np.isin(keys,shared).reshape(3,len(tris))
  isolated=int(np.sum(~is_shared.any(axis=0)))
  return len(verts)/len(tris),len(shared)/len(tris),isolated
 def test_coherent_decimation_preserves_shared_edges_and_avoids_confetti(self):
  rgb=np.full((160,200,3),128,np.uint8)
  depth=np.ones((160,200),dtype=float)
  depth[:,48:56]=np.nan
  depth[:,100:]=4.0
  k=np.array([[200.,0,100.],[0,200.,80.],[0,0,1.]])
  t=np.eye(4)
  m=SurfaceMesh(stride=4)
  self.assertTrue(m.add(rgb,depth,k,t,'map',1.))
  full=m.snapshot()
  self.assertGreater(full['total_triangles'],2500)
  for budget,max_v_per_t in ((1800,.72),(1000,.72),(60,.85)):
   dec=m.snapshot(max_triangles=budget)
   self.assertTrue(dec['preview_simplified'])
   self.assertLessEqual(len(dec['triangles']),budget)
   v_per_t,shared_per_t,isolated=self._edge_coherence(dec)
   self.assertLess(v_per_t,max_v_per_t,f'vertex inflation too high at budget={budget}: {v_per_t}')
   self.assertGreater(shared_per_t,1.0,f'shared edge ratio too low at budget={budget}: {shared_per_t}')
   self.assertEqual(isolated,0,f'confetti isolated triangles at budget={budget}: {isolated}')
   verts=np.asarray(dec['vertices'])
   for tri in dec['triangles']:
    self.assertLess(np.ptp(verts[tri,2]),.1)
 def test_coherent_decimation_handles_legacy_split_triangle_order(self):
  rgb=np.zeros((96,128,3),np.uint8);depth=np.ones((96,128),dtype=float)
  k=np.array([[150.,0,64.],[0,150.,48.],[0,0,1.]]);t=np.eye(4)
  m=SurfaceMesh(stride=4);self.assertTrue(m.add(rgb,depth,k,t,'map',1.))
  saved=copy.deepcopy(m.persist())
  tris=np.asarray(saved['patches'][0]['indices'])
  upper=tris[tris[:,1]>tris[:,2]];lower=tris[tris[:,1]<tris[:,2]]
  saved['patches'][0]['indices']=np.concatenate((upper,lower),axis=0).tolist()
  restored=SurfaceMesh(stride=4);restored.restore(saved)
  dec=restored.snapshot(max_triangles=400)
  self.assertTrue(dec['preview_simplified'])
  self.assertLessEqual(len(dec['triangles']),400)
  v_per_t,shared_per_t,isolated=self._edge_coherence(dec)
  self.assertLess(v_per_t,.72);self.assertGreater(shared_per_t,1.0);self.assertEqual(isolated,0)
 def test_quantized_cache_key_ignores_submillimeter_jitter_and_invalidates_real_shift(self):
  rgb,depth,k,t=self.frame()
  m=SurfaceMesh(stride=4)
  self.assertTrue(m.add(rgb,depth,k,t,'map',1.,{'id':3,'pose':{'x':0.,'y':0.,'yaw':0.}}))
  base_yaw=math.radians(5.7)
  base=m.snapshot({3:{'x':1.25,'y':-0.5,'yaw':base_yaw}})
  jitter=m.snapshot({3:{'x':1.25+1e-9,'y':-0.5-1e-9,'yaw':base_yaw+1e-9}})
  self.assertIs(jitter,base)
  self.assertEqual(jitter['version'],base['version'])
  sub_step=m.snapshot({3:{'x':1.2504,'y':-0.5004,'yaw':base_yaw+math.radians(0.04)}})
  self.assertIs(sub_step,base)
  wrap_pos=m.snapshot({3:{'x':1.0,'y':0.0,'yaw':math.pi-1e-9}})
  wrap_neg=m.snapshot({3:{'x':1.0,'y':0.0,'yaw':-math.pi+1e-9}})
  self.assertIs(wrap_neg,wrap_pos)
  shifted_pos=m.snapshot({3:{'x':1.252,'y':-0.5,'yaw':base_yaw}})
  self.assertIsNot(shifted_pos,base)
  self.assertNotEqual(shifted_pos['version'],base['version'])
  shifted_yaw=m.snapshot({3:{'x':1.252,'y':-0.5,'yaw':base_yaw+math.radians(0.2)}})
  self.assertIsNot(shifted_yaw,shifted_pos)
  self.assertNotEqual(shifted_yaw['version'],shifted_pos['version'])
 def test_archive_write_error_cleans_up_tmp_files(self):
  rgb,depth,k,t=self.frame()
  with tempfile.TemporaryDirectory() as folder:
   m=SurfaceMesh(stride=4,archive_dir=folder)
   with mock.patch.object(Path,'replace',side_effect=OSError('simulated replace failure')):
    self.assertFalse(m.add(rgb,depth,k,t,'map',1.))
   self.assertIn('OSError',m.snapshot()['archive_error'] or '')
   self.assertEqual(list(Path(folder).glob('*.tmp')),[])
   self.assertEqual(list(Path(folder).glob('*.json.gz')),[])
  with tempfile.TemporaryDirectory() as folder:
   m=SurfaceMesh(stride=4,archive_dir=folder)
   class _FailingStream:
    def __init__(self,fd):self._fd=fd
    def __enter__(self):return self
    def __exit__(self,*_):os.close(self._fd)
    def write(self,_):raise OSError('simulated write failure')
   with mock.patch('nara_surface_mesh.os.fdopen',side_effect=lambda fd,*a,**kw:_FailingStream(fd)):
    self.assertFalse(m.add(rgb,depth,k,t,'map',1.))
   self.assertIn('OSError',m.snapshot()['archive_error'] or '')
   self.assertEqual(list(Path(folder).glob('*.tmp')),[])
