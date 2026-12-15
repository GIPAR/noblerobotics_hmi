"""Closed visual doors are not free openings, even with a depth plane."""
import json,sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src/smartwheelchair/scripts'))
from nara_closed_doors import ClosedDoorObservations,surface_support,handle_support,handle_candidates


class ClosedDoorTests(unittest.TestCase):
 def fixture(self):
  rgb=np.zeros((120,160,3),np.uint8);depth=np.full((120,160),2.)
  k=np.array([[80.,0,80],[0,80.,60],[0,0,1.]])
  tf=np.array([[0.,0,1.,0],[-1.,0,0,0],[0,-1.,0,1.2],[0,0,0,1.]])
  packet=(rgb,depth,k,tf,10.,10.)
  capture={'x':0.,'y':0.,'yaw':0.,'frame_id':'map','slam_anchor':{'id':3,'pose':{'x':0.,'y':0.,'yaw':0.}}}
  proposal={'bbox':[.2,.1,.8,.9],'state':'closed','kind':'glass_sliding'}
  return proposal,packet,capture
 def test_plane_support_does_not_assert_glass_surface_or_traversability(self):
  proposal,packet,capture=self.fixture();m=ClosedDoorObservations(clock=lambda:11.)
  m.add([proposal],packet,capture,'view-1');door=m.snapshot()[0]
  self.assertEqual(door['state'],'closed_hypothesis');self.assertFalse(door['traversable'])
  self.assertFalse(door['depth_is_door_surface']);self.assertEqual(door['age_s'],1.)
  self.assertEqual(door['keyframe_id'],'view-1');self.assertAlmostEqual(door['position'][0],2.)
 def test_invalid_depth_horizontal_floor_and_open_state_do_not_create_closed_tracks(self):
  proposal,packet,capture=self.fixture();m=ClosedDoorObservations()
  p=list(packet);p[1]=np.full_like(packet[1],np.nan);m.add([proposal],p,capture,'view-1')
  p=list(packet);p[3]=np.eye(4);m.add([proposal],p,capture,'view-1')
  m.add([{**proposal,'state':'open'}],packet,capture,'view-1')
  self.assertEqual(m.snapshot(),[])
 def test_identity_slam_rebase_and_restore_require_reobservation(self):
  proposal,packet,capture=self.fixture();m=ClosedDoorObservations(clock=lambda:11.)
  m.add([proposal],packet,capture,'view-1');m.add([proposal],packet,capture,'view-2')
  self.assertEqual(len(m.snapshot()),1)
  shifted=m.snapshot({3:{'x':5.,'y':1.,'yaw':0.}})[0]
  self.assertAlmostEqual(shifted['position'][0],7.)
  n=ClosedDoorObservations(clock=lambda:11.);n.restore(m.persist())
  self.assertIsNone(n.snapshot()[0]['age_s']);json.dumps(n.snapshot(),allow_nan=False)
 def test_overlay_requires_matching_pose_and_current_depth_support(self):
  proposal,packet,capture=self.fixture();m=ClosedDoorObservations(clock=lambda:11.)
  m.add([proposal],packet,capture,'view-1');self.assertEqual(len(m.preview(packet,capture)),1)
  self.assertEqual(m.preview(packet,{**capture,'x':1.}),[])
  p=list(packet);p[1]=np.full_like(packet[1],4.);self.assertEqual(m.preview(p,capture),[])

 def test_perspective_region_reaches_handle_candidate_plane_fit(self):
  saved=np.load(Path(__file__).parent/'fixtures/handle_perspective_support.npz')
  args=[saved[k] for k in ('depth','k','transform','bbox')]
  self.assertEqual(handle_candidates(*args),[],'The unmasked rectangle mixes wall/floor and fails')
  candidates=handle_candidates(*args,support_polygon=saved['support_polygon'])
  self.assertEqual(len(candidates),1)
  measured=handle_support(*args[:3],candidates[0]['bbox'])
  self.assertIsNotNone(measured)
  self.assertEqual(measured['multi_view_count'],1)
  self.assertFalse(measured['opposing_surfaces_confirmed'])
  self.assertEqual(handle_candidates(np.full_like(args[0],np.nan),*args[1:],support_polygon=saved['support_polygon']),[])

 def test_uniform_background_is_not_a_handle_but_foreground_support_is_measured(self):
  _,packet,_=self.fixture();bbox=[.425,.425,.475,.575]
  self.assertIsNone(handle_support(packet[1],packet[2],packet[3],bbox))
  depth=packet[1].copy();depth[51:69,68:76]=1.7
  handle=handle_support(depth,packet[2],packet[3],bbox)
  self.assertIsNotNone(handle);self.assertAlmostEqual(handle['position'][0],1.7)
  self.assertEqual(handle['source'],'visual_rgbd_foreground')
  self.assertEqual(handle['multi_view_count'],1)
  self.assertEqual(handle['position_semantics'],'visible_surface_centroid')
  self.assertEqual(handle['extent_status'],'visible_surface_only')
  self.assertFalse(handle['opposing_surfaces_confirmed'])
  self.assertGreaterEqual(len(handle['points']),12)
  self.assertTrue(np.allclose(np.asarray(handle['points'])[:,0],1.7))
  depth[51:69,68:76]=np.nan
  self.assertIsNone(handle_support(depth,packet[2],packet[3],bbox))

 def test_handle_visible_surface_points_rebase_with_slam_without_claiming_hidden_extent(self):
  proposal,packet,capture=self.fixture();proposal['handle_bbox']=[.425,.425,.475,.575]
  packet=list(packet);packet[1][51:69,68:76]=1.7
  m=ClosedDoorObservations(clock=lambda:11.);m.add([proposal],packet,capture,'view-1')
  before=m.snapshot()[0]['handle'];angle=.6
  shifted=m.snapshot({3:{'x':5.,'y':1.,'yaw':angle}})[0]['handle']
  rotation=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
  expected=np.asarray(before['points']).copy();expected[:,:2]=expected[:,:2]@rotation.T+[5.,1.]
  self.assertTrue(np.allclose(shifted['points'],expected))
  self.assertFalse(shifted['opposing_surfaces_confirmed'])
  self.assertTrue(np.allclose(np.asarray(shifted['bounds_3d']),[expected.min(axis=0),expected.max(axis=0)]))

 def test_foreground_candidate_selects_detail_without_asserting_handle_semantics(self):
  proposal,packet,_=self.fixture()
  self.assertEqual(handle_candidates(packet[1],packet[2],packet[3],proposal['bbox']),[])
  depth=packet[1].copy();depth[52:68,70:75]=1.85
  proposals=handle_candidates(depth,packet[2],packet[3],proposal['bbox'])
  self.assertEqual(len(proposals),1)
  self.assertEqual(proposals[0]['source'],'rgbd_protrusion_candidate')
  self.assertNotIn('position',proposals[0]);self.assertNotIn('traversable',proposals[0])
  # A broad foreground panel is not a grip-sized detail candidate.
  depth=packet[1].copy();depth[35:85,40:120]=1.7
  self.assertEqual(handle_candidates(depth,packet[2],packet[3],proposal['bbox']),[])

 def test_handle_needs_independent_views_and_rebases_with_slam(self):
  proposal,packet,capture=self.fixture();proposal['handle_bbox']=[.425,.425,.475,.575]
  packet=list(packet);packet[1][51:69,68:76]=1.7
  m=ClosedDoorObservations(clock=lambda:11.)
  m.add([proposal],packet,capture,'view-1')
  for stamp in (11.,12.,13.):
   packet[4]=stamp;m.add([proposal],packet,capture,'view-'+str(stamp))
  self.assertEqual(m.snapshot()[0]['handle']['multi_view_count'],1)
  for yaw in (.2,.4):
   packet[4]+=1
   m.add([proposal],packet,{**capture,'yaw':yaw},'view-'+str(yaw))
  self.assertEqual(m.snapshot()[0]['handle']['multi_view_count'],3)
  rebased=m.snapshot({3:{'x':5.,'y':1.,'yaw':0.}})[0]
  self.assertAlmostEqual(rebased['handle']['position'][0],6.7)
  self.assertAlmostEqual(rebased['handle_views'][0]['x'],5.)

 def test_uncertain_door_is_remembered_without_becoming_closed_or_traversable(self):
  proposal,packet,capture=self.fixture();m=ClosedDoorObservations(clock=lambda:11.)
  m.add([{**proposal,'state':'unknown'}],packet,capture,'view-unknown')
  door=m.snapshot()[0]
  self.assertEqual(door['state'],'unknown_hypothesis');self.assertFalse(door['traversable'])
  self.assertIsNone(door['handle'])
  self.assertEqual(m.preview(packet,capture)[0]['label'],'porta: estado incerto')

 def test_visual_handle_can_be_tracked_by_new_depth_without_repeating_visual_confirmation(self):
  proposal,packet,capture=self.fixture();packet=list(packet)
  packet[1][52:68,70:75]=1.85
  proposal={**proposal,'state':'unknown','handle_bbox':[70/160,52/120,75/160,68/120]}
  m=ClosedDoorObservations(clock=lambda:11.);m.add([proposal],packet,capture,'view-1')
  for yaw in (.2,.4):
   packet[4]+=1
   m.add([{**proposal,'handle_bbox':None,'handle_evaluation':'uncertain'}],packet,{**capture,'yaw':yaw},str(yaw))
  handle=m.snapshot()[0]['handle']
  self.assertEqual(handle['multi_view_count'],3)
  self.assertEqual(handle['verification'],'prior_visual_hypothesis_with_current_rgbd_tracking')
  packet[4]+=1
  m.add([{**proposal,'handle_bbox':None,'handle_evaluation':'other'}],packet,{**capture,'yaw':.6},'negative')
  self.assertIsNone(m.snapshot()[0]['handle'])

 def test_current_depth_refreshes_geometry_during_dialogue_but_not_semantic_age_or_view_count(self):
  proposal,packet,capture=self.fixture();packet=list(packet);clock=[10.]
  packet[1][52:68,70:75]=1.85
  proposal={**proposal,'state':'unknown','handle_bbox':[70/160,52/120,75/160,68/120]}
  m=ClosedDoorObservations(clock=lambda:clock[0]);m.add([proposal],packet,capture,'original-view')
  clock[0]=35.;packet[4]=35.;packet[5]=35.;m.track(packet,capture)
  door=m.snapshot()[0]
  self.assertEqual(door['age_s'],0.);self.assertEqual(door['semantic_age_s'],25.)
  self.assertEqual(door['keyframe_id'],'original-view');self.assertEqual(door['stamp_s'],10.)
  self.assertEqual(door['handle']['multi_view_count'],1)
  clock[0]=36.;m.track(packet,capture)
  self.assertEqual(m.snapshot()[0]['age_s'],1.,'A repeated packet cannot refresh receipt time')
  packet[4]=36.;packet[5]=36.;packet[1][:]=2.
  m.track(packet,capture)
  self.assertEqual(m.snapshot()[0]['age_s'],1.,'Lost foreground must not refresh the handle')
  packet[1][52:68,70:75]=1.85
  m.track(packet,{**capture,'yaw':.2})
  self.assertEqual(m.snapshot()[0]['age_s'],1.,'Old pixels do not follow a rotated camera')
  clock[0]=135.;packet[4]=135.;packet[5]=135.;m.track(packet,capture)
  self.assertEqual(m.snapshot()[0]['age_s'],100.,'Geometry cannot renew old semantic interpretation indefinitely')


 def test_each_handle_camera_uses_its_own_slam_anchor_without_reapplying_a_correction(self):
  proposal,packet,capture=self.fixture();packet=list(packet);packet[1][52:68,70:75]=1.85
  proposal={**proposal,'handle_bbox':[70/160,52/120,75/160,68/120]}
  m=ClosedDoorObservations(clock=lambda:11.);m.add([proposal],packet,capture,'view-1')
  second={**capture,'yaw':.2,'slam_anchor':{'id':4,'pose':{'x':0.,'y':0.,'yaw':0.}}}
  packet[4]=11.;m.add([proposal],packet,second,'view-2')
  poses={3:{'x':.2,'y':0.,'yaw':0.},4:{'x':0.,'y':.3,'yaw':0.}}
  corrected=m.snapshot(poses)[0]['handle_views']
  self.assertTrue(np.allclose(corrected[0]['camera_origin'],[.2,0,1.2]))
  self.assertTrue(np.allclose(corrected[1]['camera_origin'],[0,.3,1.2]))
  # Third observation is already in the optimized map. Old view evidence must
  # retain its original anchor rather than receiving the correction twice.
  packet[3]=packet[3].copy();packet[3][1,3]=.3;packet[4]=12.
  third={**capture,'y':.3,'yaw':.4,'slam_anchor':{'id':5,'pose':{'x':0.,'y':.3,'yaw':0.}}}
  poses[5]={'x':0.,'y':.3,'yaw':0.}
  m.add([proposal],packet,third,'view-3',poses=poses)
  again=m.snapshot(poses)[0]['handle_views']
  # The first anchor moved its handle >8cm away from the new metric
  # cluster. Preserve the raw history, but do not count it as current support.
  self.assertEqual(len(again),2)
  self.assertTrue(np.allclose(again[0]['camera_origin'],[0,.3,1.2]))
  self.assertTrue(np.allclose(again[1]['camera_origin'],[0,.3,1.2]))
  self.assertEqual(m.snapshot(poses)[0]['handle']['multi_view_count'],2)
  self.assertEqual(len(m.entries[0]['handle_evidence']),3)
  self.assertEqual(m.entries[0]['handle_evidence'][0]['anchor']['pose'],{'x':0.,'y':0.,'yaw':0.})
  self.assertEqual(m.snapshot(poses)[0]['handle_views'],again)


 def test_inflight_rgbd_and_old_handle_compare_in_the_same_optimized_map(self):
  proposal,packet,capture=self.fixture();packet=list(packet);packet[1][52:68,70:75]=1.85
  proposal={**proposal,'handle_bbox':[70/160,52/120,75/160,68/120]}
  m=ClosedDoorObservations(clock=lambda:11.);m.add([proposal],packet,capture,'view-1')
  before=m.snapshot()[0];angle=.6
  poses={3:{'x':5.,'y':1.,'yaw':angle}}
  # Image and TF were frozen BEFORE optimization; the model replied after it.
  packet[4]=11.;m.add([proposal],packet,{**capture,'yaw':.2},'view-2',poses=poses)
  after=m.snapshot(poses)
  self.assertEqual(len(after),1)
  self.assertEqual(after[0]['id'],before['id'])
  self.assertEqual(after[0]['handle']['multi_view_count'],2)
  r=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
  self.assertTrue(np.allclose(after[0]['handle']['position'][:2],r@np.asarray(before['handle']['position'][:2])+[5.,1.]))
  self.assertTrue(np.allclose(after[0]['handle_views'][0]['camera_origin'],[5.,1.,1.2]))
  self.assertTrue(np.allclose(after[0]['handle_views'][1]['camera_origin'],[5.,1.,1.2]))


 def test_real_tilted_camera_door_and_handle_keep_metric_support(self):
  packet=np.load(Path(__file__).parent/'fixtures/tilted_door_packet.npz',allow_pickle=False)
  door=json.loads(str(packet['door']))
  support=surface_support(packet['depth'],packet['k'],packet['transform'],door['bbox'])
  self.assertIsNotNone(support,'Visible door ROI mixes a vertical plane and floor; fit the plane robustly')
  self.assertLess(abs(support['normal'][2]),.25)
  # The scene box is approximate. The production detail stage first uses
  # calibrated foreground relief to select the measured bar component.
  candidates=handle_candidates(packet['depth'],packet['k'],packet['transform'],door['bbox'])
  self.assertEqual(len(candidates),1)
  handle=handle_support(packet['depth'],packet['k'],packet['transform'],candidates[0]['bbox'])
  self.assertIsNotNone(handle,'A tilted view changes depth ALONG the same physical bar')
  self.assertGreater(handle['depth_support_pixels'],12)
  self.assertGreater(np.ptp(np.asarray(handle['points'])[:,2]),.10)
  self.assertFalse(handle['opposing_surfaces_confirmed'])

 def test_smooth_slanted_wall_is_not_depth_relief_inside_a_handle_box(self):
  _,packet,_=self.fixture();depth=np.tile(1.5+np.arange(120)[:,None]*.006,(1,160))
  for box in [[.425,.25,.475,.75],[.3,.3,.7,.7]]:
   self.assertIsNone(handle_support(depth,packet[2],packet[3],box))

 def test_oblique_arrival_uses_measured_foreground_inside_current_visual_box(self):
  with np.load(Path(__file__).parent/'fixtures/oblique_handle_arrival.npz', allow_pickle=False) as saved:
   depth,k,transform=[saved[name] for name in ('depth','k','transform')]
   proposal=json.loads(str(saved['proposal']))
  packet=(np.zeros((*depth.shape,3),np.uint8),depth,k,transform,10.,10.)
  capture={'x':2.28,'y':-.84,'yaw':1.56,'frame_id':'map'}
  observed=ClosedDoorObservations(clock=lambda:11.)
  observed.add([proposal],packet,capture,'arrival-view')
  door=observed.snapshot()[0]
  handle=door['handle']
  self.assertIsNotNone(handle,'A complete foreground bar is measurable in the recorded view')
  self.assertEqual(handle['position_semantics'],'observed_central_band')
  self.assertEqual(handle['multi_view_count'],1)
  self.assertFalse(handle['opposing_surfaces_confirmed'])
  self.assertFalse(door['traversable'])
  # Foreshortening gives the upper part more pixels. The grasp reference
  # must use a measured sample near the middle of the visible bar instead.
  self.assertTrue(np.allclose(handle['position'],[3.025,-.302,1.009],atol=.015))

 def test_oblique_fallback_keeps_two_foreground_components_ambiguous(self):
  proposal,packet,capture=self.fixture()
  _,depth,k,*_=packet
  k[0,0]=k[1,1]=160.
  depth[49:71,67:72]=1.85
  depth[49:71,88:93]=1.85
  proposal={**proposal,'handle_bbox':[.36,.35,.64,.65],'handle_evaluation':'pull_handle'}
  observations=ClosedDoorObservations(clock=lambda:11.)
  observations.add([proposal],packet,capture,'ambiguous')
  self.assertIsNone(observations.snapshot()[0]['handle'])


 def test_minor_vertical_patch_in_a_floor_dominant_roi_is_not_a_door_plane(self):
  _,packet,_=self.fixture();v,u=np.mgrid[0:120,0:160]
  depth=96./np.maximum(v-60.,.01)
  depth[74:,16:40]=2.
  self.assertIsNone(surface_support(depth,packet[2],packet[3],[.1,.62,.9,1.]))

 def test_two_distinct_foreground_bars_in_one_box_remain_ambiguous(self):
  _,packet,_=self.fixture();depth=np.full((120,160),3.)
  depth[51:69,70:77]=2.;depth[51:69,83:90]=2.
  k=np.array([[160.,0,80],[0,160.,60],[0,0,1.]])
  self.assertIsNotNone(handle_support(depth,k,packet[3],[70/160,51/120,77/160,69/120]))
  self.assertIsNotNone(handle_support(depth,k,packet[3],[83/160,51/120,90/160,69/120]))
  self.assertIsNone(handle_support(depth,k,packet[3],[70/160,51/120,90/160,69/120]))


 def test_known_handle_is_reprojected_into_new_rgbd_before_visual_reconfirmation(self):
  k=np.array([[80.,0,80],[0,80.,60],[0,0,1.]])
  def scene(y):
   v,u=np.mgrid[0:120,0:160];depth=np.full((120,160),2.)
   yy=y-(u-80)*1.85/80;zz=1.2-(v-60)*1.85/80
   mask=(yy>=.1)&(yy<=.2)&(zz>=.9)&(zz<=1.3);depth[mask]=1.85
   tf=np.array([[0.,0,1.,0],[-1.,0,0,y],[0,-1.,0,1.2],[0,0,0,1.]])
   ys,xs=np.where(mask);box=[xs.min()/160,ys.min()/120,(xs.max()+1)/160,(ys.max()+1)/120]
   return (np.zeros((120,160,3),np.uint8),depth,k,tf,10.+y,10.+y),box
  first,box=scene(0.);capture={'x':0.,'y':0.,'yaw':0.,'frame_id':'map'}
  m=ClosedDoorObservations(clock=lambda:11.)
  m.add([{'bbox':[.2,.1,.8,.9],'state':'unknown','kind':'unknown','handle_bbox':box}],first,capture,'view-1')
  current,newbox=scene(.3)
  proposals=m.reprojection_candidates(current,{**capture,'y':.3})
  self.assertEqual(len(proposals),1)
  self.assertEqual(proposals[0]['proposal_origin'],'rgbd_reprojection')
  self.assertIsNone(handle_support(current[1],k,current[3],box),'Old camera pixels must not follow the robot')
  self.assertIsNotNone(handle_support(current[1],k,current[3],proposals[0]['handle_bbox']))
  self.assertEqual(m.snapshot()[0]['handle']['multi_view_count'],1,'Proposing a crop does not add evidence')
  empty=list(current);empty[1]=np.full((120,160),2.)
  self.assertEqual(m.reprojection_candidates(empty,{**capture,'y':.3}),[])

 def test_local_crop_survives_map_jump_but_requires_new_depth_and_never_counts_a_view(self):
  proposal,packet,capture=self.fixture();packet=list(packet)
  packet[1][52:68,70:75]=1.85
  proposal={**proposal,'handle_bbox':[70/160,52/120,75/160,68/120]}
  capture.pop('slam_anchor')
  capture['odometry_camera']={'frame_id':'nara/odom','session_id':'session-abc','generation':0,
                            'stamp_s':10.,'transform':packet[3].tolist()}
  m=ClosedDoorObservations(clock=lambda:11.);m.add([proposal],packet,capture,'view-1')
  before=m.snapshot()[0]
  jump=np.array([[0.,-1,0,4.],[1.,0,0,3.],[0,0,1.,0],[0,0,0,1.]])
  current=(*packet[:3],jump@packet[3],11.,11.)
  later={**capture,'x':4.,'y':3.,'yaw':np.pi/2,
         'odometry_camera':{**capture['odometry_camera'],'stamp_s':11.}}
  candidates=m.reprojection_candidates(current,later)
  self.assertEqual(len(candidates),1,'A global map jump must not misplace the current detail crop')
  self.assertEqual(candidates[0]['reprojection_basis'],'odometry')
  self.assertEqual(m.snapshot(),[before],'Crop prediction must not update semantic time, global pose or view count')
  empty=(*current[:1],np.full_like(current[1],2.),*current[2:])
  self.assertEqual(m.reprojection_candidates(empty,later),[])
  stale={**later,'odometry_camera':{**later['odometry_camera'],'session_id':'new-session'}}
  self.assertEqual(m.reprojection_candidates(current,stale),[])
  restored=ClosedDoorObservations(clock=lambda:11.);restored.restore(m.persist())
  self.assertNotIn('local_observation',restored.entries[0])
  self.assertEqual(restored.reprojection_candidates(current,later),[])

 def test_drifting_odometry_does_not_hide_a_depth_corroborated_map_crop(self):
  proposal,packet,capture=self.fixture();packet=list(packet);packet[1][52:68,70:75]=1.85
  proposal={**proposal,'handle_bbox':[70/160,52/120,75/160,68/120]}
  capture['odometry_camera']={'frame_id':'nara/odom','session_id':'session-abc','generation':0,
                            'stamp_s':10.,'transform':packet[3].tolist()}
  m=ClosedDoorObservations(clock=lambda:11.);m.add([proposal],packet,capture,'view-1')
  drift=packet[3].copy();drift[1,3]=.4
  later={**capture,'odometry_camera':{**capture['odometry_camera'],'stamp_s':11.,'transform':drift.tolist()}}
  current=(*packet[:4],11.,11.)
  result=m.reprojection_candidates(current,later)
  self.assertEqual(len(result),1,'Continuous odometry may drift; a valid map alternative must remain available')
  self.assertEqual(result[0]['reprojection_basis'],'map')
  self.assertEqual(m.snapshot()[0]['handle']['multi_view_count'],1)

 def test_expired_or_restored_handle_does_not_create_reprojection_candidates(self):
  proposal,packet,capture=self.fixture();packet=list(packet);packet[1][52:68,70:75]=1.85
  proposal={**proposal,'handle_bbox':[70/160,52/120,75/160,68/120]}
  clock=[11.];m=ClosedDoorObservations(clock=lambda:clock[0]);m.add([proposal],packet,capture,'view-1')
  clock[0]=131.
  self.assertEqual(m.reprojection_candidates(packet,capture),[])
  restored=ClosedDoorObservations(clock=lambda:11.);restored.restore(m.persist())
  self.assertEqual(restored.reprojection_candidates(packet,capture),[])


if __name__=='__main__':unittest.main()


class HandleHistoryTests(unittest.TestCase):
 fixture=ClosedDoorTests.fixture
 def history_fixture(self):
  proposal,packet,capture=self.fixture();packet=list(packet);packet[1][52:68,70:75]=1.85
  return {**proposal,'handle_bbox':[70/160,52/120,75/160,68/120],'handle_evaluation':'pull_handle'},packet,capture

 def test_current_negative_blocks_authority_but_fresh_reconfirmation_can_use_consistent_history(self):
  proposal,packet,capture=self.history_fixture();clock=[11.];m=ClosedDoorObservations(clock=lambda:clock[0])
  for stamp,yaw in [(10.,0.),(11.,.2)]:
   packet[4]=stamp;packet[5]=stamp;m.add([proposal],packet,{**capture,'yaw':yaw},str(stamp))
  assert m.snapshot()[0]['handle']['multi_view_count']==2
  packet[4]=12.;packet[5]=12.;clock[0]=13.
  m.add([{**proposal,'handle_bbox':None,'handle_evaluation':'other'}],packet,capture,'negative')
  assert m.snapshot()[0]['handle'] is None
  assert m.snapshot()[0]['handle_views']==[]
  packet[4]=13.;packet[5]=13.;clock[0]=14.
  m.add([proposal],packet,{**capture,'yaw':-.2},'positive-again')
  assert m.snapshot()[0]['handle']['multi_view_count']==3,'A single failed image must not erase independent consistent observations'
  assert m.snapshot()[0]['keyframe_id']=='positive-again'

 def test_metric_outlier_does_not_destroy_the_other_cluster_or_widen_eight_centimeters(self):
  proposal,packet,capture=self.history_fixture();m=ClosedDoorObservations(clock=lambda:15.)
  for stamp,yaw in [(10.,0.),(11.,.2)]:
   packet[4]=stamp;packet[5]=stamp;m.add([proposal],packet,{**capture,'yaw':yaw},str(stamp))
  moved=list(packet);moved[3]=packet[3].copy();moved[3][1,3]=.3;moved[4]=12.;moved[5]=12.
  m.add([proposal],moved,{**capture,'y':.3,'yaw':.5},'different-relief')
  assert m.snapshot()[0]['handle']['multi_view_count']==1
  packet[4]=13.;packet[5]=13.;m.add([proposal],packet,{**capture,'yaw':-.2},'original-relief')
  assert m.snapshot()[0]['handle']['multi_view_count']==3

 def test_old_images_duplicates_and_restore_never_recover_handle_authority(self):
  proposal,packet,capture=self.history_fixture();clock=[11.];m=ClosedDoorObservations(clock=lambda:clock[0])
  m.add([proposal],packet,capture,'first')
  for _ in range(4):m.add([proposal],packet,{**capture,'yaw':.4},'same-image')
  assert m.snapshot()[0]['handle']['multi_view_count']==1
  packet[4]=12.;packet[5]=12.;clock[0]=13.
  m.add([{**proposal,'handle_bbox':None,'handle_evaluation':'other'}],packet,capture,'negative')
  old=list(packet);old[4]=11.;old[5]=11.
  m.add([proposal],old,{**capture,'yaw':-.3},'late-old-image')
  assert m.snapshot()[0]['handle'] is None,'Late old inference must not overwrite a newer contradiction'
  clock[0]=141.;packet[4]=141.;packet[5]=141.
  m.add([proposal],packet,{**capture,'yaw':-.3},'new-session-time')
  assert m.snapshot()[0]['handle']['multi_view_count']==1
  saved=m.persist();assert all('handle_evidence' not in d for d in saved)
  restored=ClosedDoorObservations(clock=lambda:142.);restored.restore(saved)
  packet[4]=142.;packet[5]=142.;restored.add([proposal],packet,capture,'fresh-after-restore')
  assert restored.snapshot()[0]['handle']['multi_view_count']==1

 def test_graph_optimization_and_a_new_negative_revoke_previously_sufficient_support(self):
  proposal,packet,capture=self.history_fixture();m=ClosedDoorObservations(clock=lambda:15.)
  for stamp,yaw,anchor in [(10.,0.,3),(11.,.2,4),(12.,-.2,5)]:
   packet[4]=stamp;packet[5]=stamp
   at={**capture,'yaw':yaw,'slam_anchor':{'id':anchor,'pose':{'x':0.,'y':0.,'yaw':0.}}}
   m.add([proposal],packet,at,str(stamp))
  assert m.snapshot()[0]['handle']['multi_view_count']==3
  poses={3:{'x':0.,'y':.3,'yaw':0.},4:{'x':0.,'y':0.,'yaw':0.},5:{'x':0.,'y':0.,'yaw':0.}}
  assert m.snapshot(poses)[0]['handle']['multi_view_count']==2,'Optimization must recheck per-view metric consistency'
  assert m.snapshot()[0]['handle']['multi_view_count']==3,'Snapshot must not mutate the retained raw evidence'
  packet[4]=13.;packet[5]=13.
  m.add([{**proposal,'handle_bbox':None,'handle_evaluation':'other'}],packet,capture,'negative')
  assert m.snapshot()[0]['handle'] is None and m.snapshot()[0]['handle_views']==[]
  assert len(m.entries[0]['handle_evidence'])==3

 def test_mission_scoped_observation_cannot_update_an_unrelated_door(self):
  proposal,packet,capture=self.history_fixture();m=ClosedDoorObservations(clock=lambda:12.)
  m.add([proposal],packet,capture,'first');identifier=m.snapshot()[0]['id'];before=m.snapshot()
  shifted=list(packet);shifted[3]=packet[3].copy();shifted[3][1,3]=2.;shifted[4]=11.;shifted[5]=11.
  m.add([proposal],shifted,{**capture,'y':2.},'neighbor',expected_door_id=identifier)
  assert m.snapshot()==before
  m.add([proposal],packet,capture,'unowned',expected_door_id='nonexistent')
  assert m.snapshot()==before

 def test_generalized_protrusion_detects_horizontal_lever_and_compact_knob_while_rejecting_panels(self):
  proposal,packet,_=self.fixture()
  k=np.array([[160.,0,80],[0,160.,60],[0,0,1.]])
  # Horizontal lever (~18 cm wide x 4.5 cm tall at z=1.85 m -> ~16 px x 4 px)
  depth_lever=packet[1].copy();depth_lever[58:62,72:88]=1.85
  lever_cands=handle_candidates(depth_lever,k,packet[3],proposal['bbox'])
  self.assertEqual(len(lever_cands),1)
  self.assertEqual(lever_cands[0]['protrusion_shape'],'horizontal_lever')
  measured_lever=handle_support(depth_lever,k,packet[3],lever_cands[0]['bbox'])
  self.assertIsNotNone(measured_lever)
  self.assertEqual(measured_lever['position_semantics'],'observed_central_band')
  # Compact door knob (~7 cm x 7 cm at z=1.85 m -> ~6 px x 6 px)
  depth_knob=packet[1].copy();depth_knob[57:63,77:83]=1.85
  knob_cands=handle_candidates(depth_knob,k,packet[3],proposal['bbox'])
  self.assertEqual(len(knob_cands),1)
  self.assertEqual(knob_cands[0]['protrusion_shape'],'compact_knob')
  # Broad foreground panel must still be rejected.
  depth_panel=packet[1].copy();depth_panel[30:90,40:120]=1.75
  self.assertEqual(handle_candidates(depth_panel,k,packet[3],proposal['bbox']),[])

 def test_region_candidates_prefers_loop_closed_map_over_drifted_odometry_when_slam_poses_exist(self):
  proposal,packet,capture=self.history_fixture()
  capture['odometry_camera']={'frame_id':'nara/odom','session_id':'session-1','generation':0,
                              'stamp_s':10.,'transform':packet[3].tolist()}
  m=ClosedDoorObservations(clock=lambda:11.)
  m.add([proposal],packet,capture,'view-1')
  door_id=m.snapshot()[0]['id']
  # Simulate lateral wall-plane odometry drift (12 cm along Y) where plane residual stays 0.
  drifted_odom=packet[3].copy();drifted_odom[1,3]+=0.12
  later={**capture,'odometry_camera':{**capture['odometry_camera'],'stamp_s':11.,'transform':drifted_odom.tolist()}}
  current=(*packet[:4],11.,11.)
  poses={3:{'x':0.,'y':0.,'yaw':0.}}
  regions=m.region_candidates(current,later,poses=poses,expected_door_id=door_id,localized=True)
  self.assertEqual(len(regions),1)
  self.assertEqual(regions[0]['reprojection_basis'],'map')

 def test_projected_preview_includes_frame_id_and_closed_or_glass_status(self):
  proposal,packet,capture=self.fixture()
  m=ClosedDoorObservations(clock=lambda:11.)
  m.add([{**proposal,'observed_portal_id':'portal-3'}],packet,capture,'view-1')
  projected=m.projected_preview(packet,capture,localized=True)
  self.assertEqual(len(projected),1)
  entry=projected[0]
  self.assertEqual(entry['frame_id'],'map')
  self.assertEqual(entry['opening_status'],'closed_or_glass')
  self.assertTrue(entry['glass_hypothesis'])
  self.assertNotIn('x',entry)
  self.assertNotIn('y',entry)

 def test_glass_hypothesis_state_and_portal_link_stay_fail_closed(self):
  proposal,packet,capture=self.fixture()
  m=ClosedDoorObservations(clock=lambda:11.)
  m.add([{**proposal,'state':'glass_hypothesis','observed_portal_id':'portal-7'}],packet,capture,'view-glass')
  door=m.snapshot()[0]
  self.assertEqual(door['state'],'glass_hypothesis')
  self.assertTrue(door['glass_hypothesis'])
  self.assertEqual(door['observed_portal_id'],'portal-7')
  self.assertFalse(door['traversable'])
  prev=m.preview(packet,capture)[0]
  self.assertEqual(prev['label'],'porta de vidro (hipótese)')
  self.assertEqual(prev['opening_status'],'closed_or_glass')
  proj=m.projected_preview(packet,capture,localized=True)[0]
  self.assertEqual(proj['label'],'porta de vidro (hipótese)')
  self.assertEqual(proj['frame_id'],'map')

 def test_record_transparent_hypothesis_persists_glass_door_without_depth_plane(self):
  _,packet,capture=self.fixture()
  # Simulate clear stereo depth passing straight through transparent glass (no leaf plane).
  open_depth=np.full_like(packet[1],6.0)
  open_packet=(packet[0],open_depth,*packet[2:])
  geom={'x':2.0,'y':0.0,'yaw':0.0,'width_m':1.6,
        'frame_outline_3d':[[2.,.8,0.],[2.,.8,2.2],[2.,-.8,2.2],[2.,-.8,0.]]}
  m=ClosedDoorObservations(clock=lambda:11.)
  door_id=m.record_transparent_hypothesis(
      'portal-glass',state='glass_hypothesis',packet=open_packet,capture=capture,
      keyframe_id='view-glass',geometry=geom,kind='glass_sliding',bbox=[.2,.1,.8,.9],
      description='Porta de vidro transparente com reflexo.',
  )
  self.assertIsNotNone(door_id)
  door=m.snapshot()[0]
  self.assertEqual(door['id'],door_id)
  self.assertEqual(door['state'],'glass_hypothesis')
  self.assertTrue(door['glass_hypothesis'])
  self.assertEqual(door['observed_portal_id'],'portal-glass')
  self.assertFalse(door['traversable'])
  self.assertFalse(door['depth_is_door_surface'])
  self.assertIsNone(door['handle'])

 def test_opening_evidence_on_closed_door_revoked_on_map_change_or_restore(self):
  proposal,packet,capture=self.fixture()
  capture={**capture,'map_id':'map-1'}
  m=ClosedDoorObservations(clock=lambda:11.)
  m.add([{**proposal,'observed_portal_id':'portal-1'}],packet,capture,'view-1')
  ev={'source':'frontal_rgbd_vlm','leaf_state':'open','stamp_s':10.}
  self.assertTrue(m.set_opening_evidence('portal-1',ev))
  self.assertEqual(m.snapshot()[0]['opening_evidence']['leaf_state'],'open')
  # Restore strips transient opening_evidence.
  restored=ClosedDoorObservations(clock=lambda:11.)
  restored.restore(m.persist())
  self.assertNotIn('opening_evidence',restored.snapshot()[0])
  # Map invalidation strips opening_evidence.
  m.invalidate_map('map-2')
  self.assertNotIn('opening_evidence',m.snapshot()[0])
