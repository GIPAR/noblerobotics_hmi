"""RGB-D camera fixtures; no LaserScan, Gazebo ground truth or LLM service."""
import json
from pathlib import Path
import sys
import tempfile
import threading
import time
from collections import deque
import unittest
from types import SimpleNamespace
from unittest.mock import Mock,patch

import numpy as np
from rclpy.time import Time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src/smartwheelchair/scripts'))
from nara_door_vision import detect_doors,DoorVisionDetector,frame_proposals
from nara_visit_memory import VisitMemory,EVENT_ROOM_TRANSITION
from nara_rgbd_mapping import MappingService


def camera(width=.9):
    rgb=np.full((240,320,3),150,np.uint8)
    rgb[30:210,96:104]=[54,87,107];rgb[30:210,216:224]=[54,87,107]
    rgb[30:38,96:224]=[54,87,107]
    depth=np.full((240,320),4.,np.float32)
    depth[30:210,96:104]=2.;depth[30:210,216:224]=2.;depth[30:38,96:224]=2.
    k=np.array([[224/width,0,160],[0,224/width,120],[0,0,1.]])
    tf=np.array([[0.,0,1,0],[-1.,0,0,0],[0,-1.,0,1.2],[0,0,0,1.]])
    return rgb,depth,k,tf


def capture(x,stamp):return {'x':x,'y':0.,'yaw':0.,'stamp_s':stamp,'frame_id':'map'}


class DoorRGBDTests(unittest.TestCase):
    def test_observed_surface_inside_glass_frame_offers_help_but_never_crossing(self):
        from backend.agent.context import current_door_observations
        from nara_closed_doors import ClosedDoorObservations

        fixtures = Path(__file__).parent / 'fixtures'
        mapping = MappingService.__new__(MappingService)
        mapping.lock = threading.RLock()
        mapping.generation = 1
        mapping.slam_poses = {}
        mapping.closed_doors = ClosedDoorObservations()
        mapping.persistence_status = {'localization': 'slam_live'}
        mapping.status = {}
        mapping.memory = VisitMemory(map_id='fixture')
        mapping.detection_frames = deque(maxlen=8)
        mapping.object_preview_detector = SimpleNamespace(detect=lambda rgb: [], model=None, error=None)
        mapping._emit_room_transitions = Mock()
        with patch.dict('os.environ', {'NARA_DOOR_PROFILE':'edges','NARA_DOOR_YOLO_WEIGHTS':'',
                                      'NARA_SIM_OPAQUE_DEPTH_APERTURES':'0'}):
            mapping.door_detector = DoorVisionDetector()
            for index, (fixture, expect_assistance) in enumerate((
                    ('door_inner_jamb_rgbd.npz', False),
                    ('frontal_glass_door_far_rgbd.npz', True),
                    ('frontal_glass_door_rgbd.npz', True),
                    ('recessed_glass_with_visible_frame_rgbd.npz', True)), 1):
                with self.subTest(fixture=fixture), np.load(fixtures / fixture) as data:
                    mapping.packet = (*(data[key] for key in ('rgb','depth','k','transform')),
                                      float(index), time.monotonic())
                    pose = capture(float(data['transform'][0, 3]), float(index))
                    mapping.memory.track_pose((pose['x'], 0., 0.), None, pose, float(index))
                    mapping._detect_doors(mapping.packet, pose, mapping.memory, 1)
                    snapshot = {'frame_id':'map', 'sensor_age_s':0.1,
                                'semantic_memory':{'last_visit_pose':[pose['x'], 0., 0.],
                                                   'portals':mapping.memory.portals},
                                'closed_doors':mapping.closed_doors.snapshot()}
                    observed = current_door_observations(mapping, snapshot)
                    uncertain = [door for door in observed if door['state']=='unknown_hypothesis']
                    self.assertEqual(len(uncertain), int(expect_assistance))
                    if uncertain:
                        self.assertEqual(uncertain[0]['kind'], 'unknown')
                        self.assertEqual(uncertain[0]['source'], 'rgbd_blocking_surface')
                        self.assertFalse(uncertain[0]['traversable'])
                        self.assertTrue(all(door.get('blocking_surface_measured') for door in mapping.detection_preview['doors']))
                        if fixture == 'recessed_glass_with_visible_frame_rgbd.npz':
                            self.assertEqual(len(observed), 1)
                            portal_id = snapshot['semantic_memory']['portals'][-1]['id']
                            self.assertEqual(uncertain[0]['observed_portal_id'], portal_id)
                            self.assertTrue(uncertain[0]['portal_geometry_verified'])
                            registry = SimpleNamespace(portal_has_binding=Mock(return_value=True))
                            with patch('backend.doors.bound_device_runtime', return_value=registry):
                                bound, = current_door_observations(mapping, snapshot)
                            self.assertEqual(bound['id'], portal_id)
                            self.assertEqual(bound['state'], 'opening_uncertain')
                            self.assertTrue(bound['blocking_surface_measured'])
                            self.assertTrue(bound['portal_geometry_verified'])

    def test_recessed_closed_leaf_is_not_asserted_to_be_open(self):
        rgb,depth,k,tf=camera()
        rgb[38:210,104:216]=[110,70,40]
        depth[38:210,104:216]=2.4
        with patch.dict('os.environ',{'NARA_DOOR_PROFILE':'edges','NARA_DOOR_YOLO_WEIGHTS':''}):
            doors=DoorVisionDetector().detect(rgb,depth,k,tf)
        self.assertTrue(doors,'The jamb geometry can still be measured')
        self.assertNotEqual(doors[0]['state'],'open')
        self.assertFalse(doors[0].get('traversable',False))
    def test_real_rgbd_fixture_measures_inner_jambs_not_outer_frame(self):
        # Fixture oracle is the simulated collision gap (~1.82m), used only in
        # this test. Production sees only RGB, depth, calibration and TF.
        data=np.load(Path(__file__).parent/'fixtures/door_inner_jamb_rgbd.npz')
        proposals=frame_proposals(data['rgb'],'edges')
        doors=detect_doors(data['rgb'],data['depth'],data['k'],data['transform'],proposals=proposals)
        self.assertEqual(len(doors),1)
        self.assertGreaterEqual(doors[0]['width_m'],1.72)
        self.assertLessEqual(doors[0]['width_m'],1.92)

    def test_default_edge_profile_measures_inner_aperture(self):
        with patch.dict('os.environ',{'NARA_DOOR_PROFILE':'edges','NARA_DOOR_YOLO_WEIGHTS':''}):
            detector=DoorVisionDetector()
        for width in (.8,.9,1.,1.6):
            with self.subTest(width=width):
                doors=detector.detect(*camera(width))
                self.assertEqual(len(doors),1)
                self.assertAlmostEqual(doors[0]['width_m'],width,delta=.04)

    def test_oblique_rgbd_fixture_preserves_both_openings(self):
        data=np.load(Path(__file__).parent/'fixtures/door_oblique_jamb_rgbd.npz')
        proposals=frame_proposals(data['rgb'],'edges')
        doors=detect_doors(data['rgb'],data['depth'],data['k'],data['transform'],proposals=proposals)
        self.assertEqual(len(doors),2)
        for door in doors:
            self.assertGreaterEqual(door['width_m'],1.65)
            self.assertLessEqual(door['width_m'],1.95)

    def test_one_height_of_depth_discontinuity_cannot_authorize_opening(self):
        rgb,depth,k,tf=camera();depth[:]=2.
        depth[110:114,104:216]=4.
        self.assertEqual(detect_doors(rgb,depth,k,tf),[])

    def test_background_edges_do_not_connect_jambs_from_different_doors(self):
        import cv2
        rgb=np.full((480,640,3),150,np.uint8);color=(55,55,55)
        for polygon in ([(40,55),(200,110),(200,127),(40,77)],[(400,110),(560,55),(560,77),(400,127)]):
            cv2.fillPoly(rgb,[np.array(polygon)],color)
        for x,top,bottom in ((40,55,430),(192,110,330),(400,110,330),(552,55,430)):
            cv2.rectangle(rgb,(x,top),(x+8,bottom),color,-1)
        # A distant horizontal edge lies in the old wide search band, but does
        # not connect the tops of any pair of jambs from opposite openings.
        cv2.line(rgb,(20,130),(620,130),color,2)
        proposals=frame_proposals(rgb,'edges')
        self.assertTrue(proposals)
        self.assertFalse(any(p['bbox'][0]<.2 and p['bbox'][2]>.6 for p in proposals),proposals)
    def test_oblique_near_frame_keeps_both_jambs_despite_different_heights(self):
        import cv2
        rgb=np.full((480,640,3),150,np.uint8);color=(54,87,107)
        cv2.rectangle(rgb,(7,58),(48,449),color,-1)
        cv2.rectangle(rgb,(189,161),(198,336),color,-1)
        cv2.fillPoly(rgb,[np.array([[7,58],[198,161],[198,178],[7,108]])],color)
        proposals=frame_proposals(rgb)
        self.assertTrue(proposals,'A near jamb twice as tall is ordinary perspective, not missing evidence')
        self.assertTrue(any(p['bbox'][0]<.1 and .28<p['bbox'][2]<.33 for p in proposals))

    def test_outer_frame_and_inner_aperture_are_distinct(self):
        door=detect_doors(*camera())[0]
        self.assertEqual(door['component'],'clear_aperture')
        self.assertEqual(door['leaf_state'],'unknown')
        self.assertLess(door['frame_bbox'][0],door['bbox'][0])
        self.assertGreater(door['frame_bbox'][2],door['bbox'][2])
        self.assertEqual(len(door['frame_outline']),4)

    def test_frame_can_be_seen_with_closed_surface_but_never_sent_as_open(self):
        with patch.dict('os.environ',{'NARA_DOOR_YOLO_WEIGHTS':''}):detector=DoorVisionDetector()
        rgb,depth,k,tf=camera();rgb[38:210,104:216]=[110,70,40];depth[:]=2.
        self.assertTrue(frame_proposals(rgb))
        self.assertEqual(detector.detect(rgb,depth,k,tf),[])
        self.assertTrue(detector.visual_candidates)
        self.assertTrue(all(p['component']=='door_frame' and p['state']=='unknown' for p in detector.visual_candidates))
        self.assertTrue(any(p.get('frame_geometry_status')=='jamb_depth_measured' and
                            len(p.get('frame_outline_3d',[]))==4 for p in detector.visual_candidates))
        self.assertTrue(all('width_m' not in p for p in detector.visual_candidates),
                        'A measured frame is not a confirmed open aperture')

    def test_leaf_and_outer_frame_boxes_never_become_metric_openings(self):
        for part in ('door_leaf','door_frame'):
            box={'source':'yolo_rgbd_frame','bbox':[104/320,30/240,216/320,210/240],
                 'component':part,'width_basis':'outer_frame'}
            self.assertEqual(detect_doors(*camera(),proposals=[box]),[])

    def test_visible_frame_without_depth_is_a_candidate_not_a_metric_door(self):
        with patch.dict('os.environ',{'NARA_DOOR_YOLO_WEIGHTS':''}):detector=DoorVisionDetector()
        rgb,depth,k,tf=camera();depth[:]=np.nan
        self.assertEqual(detector.detect(rgb,depth,k,tf),[])
        self.assertGreater(len(detector.visual_candidates),0)
        self.assertTrue(all(p['measurement_state']=='unconfirmed' for p in detector.visual_candidates))
        self.assertTrue(all('x' not in p and 'width_m' not in p for p in detector.visual_candidates))

    def test_measured_door_does_not_also_render_duplicate_candidate(self):
        with patch.dict('os.environ',{'NARA_DOOR_YOLO_WEIGHTS':''}):detector=DoorVisionDetector()
        self.assertEqual(len(detector.detect(*camera())),1)
        self.assertEqual(detector.visual_candidates,[])

    def test_measures_80_90_100_cm_inner_aperture(self):
        for width in (.8,.9,1.):
            with self.subTest(width=width):
                doors=detect_doors(*camera(width))
                self.assertEqual(len(doors),1)
                self.assertAlmostEqual(doors[0]['width_m'],width,places=3)
                self.assertTrue(doors[0]['target_width_80_100_cm'])
                self.assertAlmostEqual(doors[0]['x'],2.,places=3)
                self.assertAlmostEqual(doors[0]['y'],0.,places=3)

    def test_narrow_closed_and_missing_depth_are_rejected(self):
        self.assertEqual(detect_doors(*camera(.5)),[])
        narrow_doors=detect_doors(*camera(.7))
        self.assertEqual(len(narrow_doors),1)
        self.assertAlmostEqual(narrow_doors[0]['width_m'],.7,places=3)
        self.assertFalse(narrow_doors[0]['target_width_80_100_cm'])
        self.assertTrue(narrow_doors[0]['narrow_for_wheelchair'])
        self.assertFalse(narrow_doors[0]['wheelchair_passable_width'])
        self.assertFalse(narrow_doors[0].get('traversable',False))
        for value in (2.,np.nan,0.):
            rgb,depth,k,tf=camera();depth[:]=value
            self.assertEqual(detect_doors(rgb,depth,k,tf),[])

    def test_wider_museum_door_is_preserved_without_target_width_claim(self):
        doors=detect_doors(*camera(1.6))
        self.assertEqual(len(doors),1);self.assertFalse(doors[0]['target_width_80_100_cm'])
        self.assertEqual(detect_doors(*camera(1.6),max_width_m=1.),[])

    def test_trained_yolo_proposals_also_require_metric_opening(self):
        packet=camera()
        box={'source':'yolo_rgbd_frame','bbox':[104/320,30/240,216/320,210/240],
             'width_basis':'clear_aperture'}
        doors=detect_doors(*packet,proposals=[box])
        self.assertEqual(len(doors),1);self.assertEqual(doors[0]['source'],'yolo_rgbd_frame')
        rgb,depth,k,tf=packet;depth[:]=2.
        self.assertEqual(detect_doors(rgb,depth,k,tf,proposals=[box]),[])

    def test_missing_configured_yolo_weights_do_not_download_or_claim_yolo(self):
        with patch.dict('os.environ',{'NARA_DOOR_YOLO_WEIGHTS':'/nonexistent/door-aperture.pt'}):
            detector=DoorVisionDetector()
        self.assertIsNone(detector.model);self.assertTrue(detector.error)
        self.assertEqual(detector.detect(*camera())[0]['source'],'opencv_rgbd_edges')

    def test_default_door_proposals_do_not_depend_on_blue_frame_colour(self):
        for colour in ([35,35,35],[90,45,20],[230,230,230],[25,90,35]):
            rgb,depth,k,tf=camera();frame=np.any(rgb!=150,axis=2);rgb[frame]=colour
            with patch.dict('os.environ',{'NARA_DOOR_PROFILE':'edges','NARA_DOOR_YOLO_WEIGHTS':''}):detector=DoorVisionDetector()
            doors=detector.detect(rgb,depth,k,tf)
            self.assertEqual(len(doors),1,colour);self.assertEqual(doors[0]['source'],'opencv_rgbd_edges')
            self.assertEqual(doors[0]['state'],'unknown')

    def test_calibrated_simulation_adapter_requires_explicit_configuration(self):
        with patch.dict('os.environ',{'NARA_DOOR_PROFILE':'disabled','NARA_DOOR_YOLO_WEIGHTS':''}):detector=DoorVisionDetector()
        self.assertEqual(detector.detect(*camera()),[])
        with patch.dict('os.environ',{'NARA_DOOR_PROFILE':'calibrated_sim','NARA_DOOR_YOLO_WEIGHTS':''}):detector=DoorVisionDetector()
        detected=detector.detect(*camera())[0]
        self.assertEqual(detected['detector_profile'],'museum_bluegrey_frames_v1')
        self.assertEqual(detected['adapter_mode'],'scenario_test_adapter')

    def test_default_frame_proposals_and_detect_doors_use_edges_and_are_channel_swap_invariant(self):
        rgb,depth,k,tf=camera()
        proposals=frame_proposals(rgb)
        self.assertTrue(proposals)
        self.assertTrue(all(p['source']=='opencv_rgbd_edges' for p in proposals))
        doors=detect_doors(rgb,depth,k,tf)
        self.assertEqual(len(doors),1)
        self.assertEqual(doors[0]['source'],'opencv_rgbd_edges')
        self.assertEqual(doors[0]['detector_profile'],'camera_edges_v1')
        self.assertNotIn('adapter_mode',doors[0])

        # Explicitly opting into calibrated_sim still works and tags adapter telemetry.
        sim_doors=detect_doors(rgb,depth,k,tf,profile='calibrated_sim')
        self.assertEqual(len(sim_doors),1)
        self.assertEqual(sim_doors[0]['detector_profile'],'museum_bluegrey_frames_v1')
        self.assertEqual(sim_doors[0]['adapter_mode'],'scenario_test_adapter')

        fixtures=Path(__file__).parent/'fixtures'
        for name in ('door_inner_jamb_rgbd.npz','door_oblique_jamb_rgbd.npz','recessed_glass_with_visible_frame_rgbd.npz'):
            with self.subTest(fixture=name), np.load(fixtures/name) as data:
                orig=detect_doors(data['rgb'],data['depth'],data['k'],data['transform'])
                swapped=detect_doors(data['rgb'][...,::-1].copy(),data['depth'],data['k'],data['transform'])
                self.assertEqual([(d['source'],d['width_m']) for d in orig],
                                 [(d['source'],d['width_m']) for d in swapped])

    def test_yolo_proposals_synthesize_3d_outline_and_never_evict_edges(self):
        from nara_detection_preview import portal_jambs_match_depth,project_measured_doors
        from nara_door_vision import surface_in_measured_passage

        # YOLO-only proposal without frame_outline synthesizes a valid 4x3 frame_outline_3d.
        rgb,depth,k,tf=camera(.9)
        yolo_box={'source':'yolo_rgbd_frame','bbox':[104/320,30/240,216/320,210/240],
                  'component':'clear_aperture','width_basis':'clear_aperture'}
        yolo_doors=detect_doors(rgb,depth,k,tf,proposals=[yolo_box])
        self.assertEqual(len(yolo_doors),1)
        outline=np.asarray(yolo_doors[0]['frame_outline_3d'],dtype=float)
        self.assertEqual(outline.shape,(4,3))
        self.assertTrue(np.isfinite(outline).all())
        self.assertTrue(yolo_doors[0].get('frame_outline_synthesized'))
        packet=(rgb,depth,k,tf,1.,10.)
        self.assertEqual(len(project_measured_doors([{'received_at':9.9,'doors':yolo_doors}],packet,10.)),1)
        self.assertTrue(portal_jambs_match_depth(yolo_doors[0],packet,10.))
        self.assertIsNone(surface_in_measured_passage(depth,k,tf,yolo_doors[0]))

        # When YOLO is prepended ahead of edges proposals, edges jamb measurements are preserved.
        combined=detect_doors(rgb,depth,k,tf,proposals=[yolo_box]+frame_proposals(rgb,'edges'))
        self.assertEqual(len(combined),1)
        self.assertEqual(combined[0]['source'],'opencv_rgbd_edges')
        self.assertIsNotNone(combined[0]['frame_outline_3d'])
        self.assertFalse(combined[0].get('frame_outline_synthesized',False))

        # Verify on real oblique fixture with pilot weights if present.
        weights=Path(__file__).resolve().parents[1]/'models/doors_nara.pt'
        if weights.is_file():
            with np.load(Path(__file__).parent/'fixtures/door_oblique_jamb_rgbd.npz') as data:
                with patch.dict('os.environ',{'NARA_DOOR_PROFILE':'edges','NARA_DOOR_YOLO_WEIGHTS':str(weights)}):
                    both=DoorVisionDetector().detect(data['rgb'],data['depth'],data['k'],data['transform'])
                self.assertEqual(len(both),2)
                for door in both:
                    self.assertEqual(door['source'],'opencv_rgbd_edges')
                    self.assertEqual(np.asarray(door['frame_outline_3d']).shape,(4,3))
                with patch.dict('os.environ',{'NARA_DOOR_PROFILE':'disabled','NARA_DOOR_YOLO_WEIGHTS':str(weights)}):
                    yolo_only=DoorVisionDetector().detect(data['rgb'],data['depth'],data['k'],data['transform'])
                self.assertEqual(len(yolo_only),2)
                for door in yolo_only:
                    self.assertEqual(door['source'],'yolo_rgbd_frame')
                    self.assertEqual(np.asarray(door['frame_outline_3d']).shape,(4,3))

    def test_inner_jamb_samples_bridges_stereo_nan_shadows_and_disparity_ramps(self):
        with np.load(Path(__file__).parent/'fixtures/door_inner_jamb_rgbd.npz') as data:
            rgb,depth,k,tf=data['rgb'],data['depth'],data['k'],data['transform']
        baseline=detect_doors(rgb,depth,k,tf)[0]['width_m']

        for gap_px in (1,3,5):
            with self.subTest(gap_px=gap_px):
                shadowed=depth.copy()
                with np.errstate(invalid='ignore'):
                    jumps=np.abs(np.diff(shadowed,axis=1))>=.25
                ys,xs=np.where(jumps)
                for off in range(gap_px):
                    shadowed[ys,np.clip(xs+1+off,0,shadowed.shape[1]-1)]=np.nan
                doors=detect_doors(rgb,shadowed,k,tf)
                self.assertEqual(len(doors),1)
                self.assertAlmostEqual(doors[0]['width_m'],baseline,delta=.05)

        ramped=depth.copy()
        for v in range(ramped.shape[0]):
            row=ramped[v].copy()
            with np.errstate(invalid='ignore'):
                diff=np.diff(row)
            for u in np.where(diff>=.25)[0]:
                if u+4<ramped.shape[1] and np.isfinite(row[u]) and np.isfinite(row[u+4]):
                    for s in range(1,4):
                        ramped[v,u+s]=row[u]+(row[u+4]-row[u])*(s/4.)
            for u in np.where(diff<=-.25)[0]:
                if u-3>=0 and np.isfinite(row[u+1]) and np.isfinite(row[u-3]):
                    for s in range(1,4):
                        ramped[v,u+1-s]=row[u+1]+(row[u-3]-row[u+1])*(s/4.)
        ramp_doors=detect_doors(rgb,ramped,k,tf)
        self.assertEqual(len(ramp_doors),1)
        self.assertAlmostEqual(ramp_doors[0]['width_m'],baseline,delta=.05)

    def _render_door_scene(self,*,roll_deg=0.,pitch_deg=0.,door_width=1.,
                           recessed_leaf_x=None,ajar_deg=None,partial_frac=None,white_on_white=False):
        import math
        h,w=240,320;fx=fy=220.;cx,cy=160.,120.
        k=np.array([[fx,0.,cx],[0.,fy,cy],[0.,0.,1.]])
        r0=np.array([[0.,0.,1.],[-1.,0.,0.],[0.,-1.,0.]])
        r,p=math.radians(roll_deg),math.radians(pitch_deg)
        rx=np.array([[1.,0.,0.],[0.,math.cos(r),-math.sin(r)],[0.,math.sin(r),math.cos(r)]])
        ry=np.array([[math.cos(p),0.,math.sin(p)],[0.,1.,0.],[-math.sin(p),0.,math.cos(p)]])
        tf=np.eye(4);tf[:3,:3]=ry@rx@r0;tf[:3,3]=[0.,0.,1.2]
        vv,uu=np.mgrid[:h,:w]
        rays_opt=np.stack([(uu-cx)/fx,(vv-cy)/fy,np.ones_like(uu,dtype=float)],axis=-1)
        rays_map=rays_opt@tf[:3,:3].T;origin=tf[:3,3]
        denom_x=np.where(np.abs(rays_map[...,0])>1e-6,rays_map[...,0],1e-6)
        t_wall=(2.5-origin[0])/denom_x
        p_wall=origin+t_wall[...,None]*rays_map
        in_open=(t_wall>0)&(np.abs(p_wall[...,1])<door_width/2)&(p_wall[...,2]>=0.)&(p_wall[...,2]<=2.1)
        in_frame=(t_wall>0)&(~in_open)&(np.abs(p_wall[...,1])<=door_width/2+.12)&(p_wall[...,2]>=0.)&(p_wall[...,2]<=2.22)
        t_back=(5.5-origin[0])/denom_x
        t_hit=np.where(in_open,t_back,t_wall)
        if recessed_leaf_x is not None:
            t_leaf=(recessed_leaf_x-origin[0])/denom_x
            p_leaf=origin+t_leaf[...,None]*rays_map
            mask_leaf=in_open&(t_leaf>0)
            if partial_frac is not None:
                mask_leaf&=(p_leaf[...,1]<=-door_width/2+partial_frac*door_width)
            t_hit=np.where(mask_leaf,t_leaf,t_hit)
        if ajar_deg is not None:
            th=math.radians(ajar_deg)
            normal=np.array([math.cos(th),-math.sin(th),0.])
            hinge=np.array([2.5,-door_width/2,0.])
            denom=rays_map@normal
            t_leaf=((hinge-origin)@normal)/np.where(np.abs(denom)>1e-6,denom,1e-6)
            p_leaf=origin+t_leaf[...,None]*rays_map
            rel=p_leaf-hinge
            s_along=rel[...,0]*math.sin(th)+rel[...,1]*math.cos(th)
            mask_leaf=in_open&(t_leaf>t_wall)&(s_along>=0.)&(s_along<=door_width)&(p_leaf[...,2]>=0.)&(p_leaf[...,2]<=2.1)
            t_hit=np.where(mask_leaf,t_leaf,t_hit)
        depth=np.where(t_hit>.25,t_hit,np.nan).astype(np.float32)
        if white_on_white:
            rgb=np.full((h,w,3),240,np.uint8)
        else:
            rgb=np.full((h,w,3),180,np.uint8);rgb[in_frame]=[60,60,60];rgb[in_open]=[130,140,145]
        return rgb,depth,k,tf

    def test_pitched_and_rolled_camera_views_preserve_tilted_jamb_measurements(self):
        for roll,pitch in ((5.,0.),(-5.,0.),(0.,8.),(5.,6.)):
            with self.subTest(roll=roll,pitch=pitch):
                doors=detect_doors(*self._render_door_scene(roll_deg=roll,pitch_deg=pitch,door_width=1.))
                self.assertEqual(len(doors),1)
                self.assertAlmostEqual(doors[0]['width_m'],1.,delta=.05)
                self.assertAlmostEqual(doors[0]['x'],2.5,delta=.05)

    def test_white_on_white_depth_only_doorway_and_zero_flat_wall_false_positives(self):
        import math
        rgb,depth,k,tf=self._render_door_scene(door_width=1.,white_on_white=True)
        doors=detect_doors(rgb,depth,k,tf)
        self.assertEqual(len(doors),1)
        self.assertAlmostEqual(doors[0]['width_m'],1.,delta=.05)
        self.assertEqual(np.asarray(doors[0]['frame_outline_3d']).shape,(4,3))

        # Flat frontal wall and 65-degree oblique continuous wall produce zero detections.
        flat_depth=np.full_like(depth,2.5)
        self.assertEqual(detect_doors(rgb,flat_depth,k,tf),[])
        uu=np.arange(depth.shape[1])[None,:]-160.
        oblique=np.broadcast_to((2.5/(1.+(uu/220.)*math.tan(math.radians(65.)))).astype(np.float32),depth.shape).copy()
        self.assertEqual(detect_doors(rgb,oblique,k,tf),[])

    def test_recessed_partial_and_ajar_leaves_are_flagged_as_blocking_surfaces(self):
        from nara_door_vision import surface_in_measured_passage

        with patch.dict('os.environ',{'NARA_DOOR_PROFILE':'edges','NARA_DOOR_YOLO_WEIGHTS':''}):
            detector=DoorVisionDetector()
        # Closed leaf recessed 0.45 m behind jambs (>0.35 m legacy cutoff, <=0.60 m unified slab).
        doors=detector.detect(*self._render_door_scene(door_width=1.,recessed_leaf_x=2.95))
        self.assertEqual(len(doors),1)
        self.assertTrue(doors[0].get('blocking_surface_measured'))
        self.assertEqual(len(detector.blocked_frames),1)
        self.assertIn('support_polygon',detector.blocked_frames[0])

        # Sliding leaf covering 55% of a 1.40 m doorway.
        partial_doors=detector.detect(*self._render_door_scene(door_width=1.4,recessed_leaf_x=2.85,partial_frac=.55))
        self.assertEqual(len(partial_doors),1)
        self.assertTrue(partial_doors[0].get('blocking_surface_measured'))
        self.assertEqual(detector.blocked_frames[0].get('obstruction_kind'),'partial_or_ajar_surface')

        # Hinged leaf ajar at 45 degrees inside the 1.40 m measured frame.
        _,ajar_depth,k,tf=self._render_door_scene(door_width=1.4,ajar_deg=45.)
        frame={'x':2.5,'y':0.,'yaw':0.,'width_m':1.4,'bbox':[.2,.05,.8,.95],
               'frame_outline_3d':[[2.5,-.7,0.],[2.5,-.7,2.1],[2.5,.7,2.1],[2.5,.7,0.]]}
        ajar_block=surface_in_measured_passage(ajar_depth,k,tf,frame)
        self.assertIsNotNone(ajar_block)
        self.assertEqual(ajar_block.get('obstruction_kind'),'partial_or_ajar_surface')

    def test_preview_reopening_identity_ghost_elimination_slam_rebase_and_model_provenance(self):
        from nara_detection_preview import (
            ObjectPreviewDetector,
            bind_door_ids,
            door_camera_view,
            project_measured_doors,
            record_detector_view,
        )
        from nara_mapping import RGBDMap

        # 1. Partial-to-full reopening preserves confirmed portal-1 identity.
        outer=[[3.,-1.,0.],[3.,-1.,2.],[3.,1.,2.],[3.,1.,0.]]
        partial_portal={'id':'portal-1','x':3.,'y':-.25,'yaw':0.,'width_m':1.10,'frame_id':'map',
                        'tracking_status':'confirmed','frame_outline_3d':outer}
        reopened={'x':3.,'y':0.,'yaw':0.,'width_m':1.80,'component':'clear_aperture',
                  'frame_outline_3d':outer}
        bind_door_ids([reopened],[],[],[partial_portal],'map')
        self.assertEqual(reopened['id'],'portal-1')
        self.assertTrue(reopened.get('reopened_from_partial'))

        # Subspan partial confirmed portal expanding to full outer frame also retains portal-1.
        subspan_portal={**partial_portal,'frame_outline_3d':[[3.,-1.,0.],[3.,-1.,2.],[3.,.1,2.],[3.,.1,0.]]}
        reopened_full={'x':3.,'y':0.,'yaw':0.,'width_m':1.80,'component':'clear_aperture',
                       'frame_outline_3d':outer}
        bind_door_ids([reopened_full],[],[],[subspan_portal],'map')
        self.assertEqual(reopened_full['id'],'portal-1')

        # 2. Perpendicular provisional jamb- candidates 20 cm apart keep distinct IDs.
        j_east={'x':2.,'y':0.,'yaw':0.}
        bind_door_ids([],[j_east],[],[],'map')
        j_north={'x':2.1,'y':.1,'yaw':np.pi/2}
        bind_door_ids([],[j_north],[{'door_candidates':[j_east]}],[],'map')
        self.assertTrue(j_east['id'].startswith('jamb-') and j_north['id'].startswith('jamb-'))
        self.assertNotEqual(j_east['id'],j_north['id'])

        # 3. Opening a closed door removes door_leaf candidate on the next frame (zero 4 s ghost).
        k=np.array([[80.,0.,50.],[0.,80.,50.],[0.,0.,1.]])
        closed_depth=np.full((100,100),2.,np.float32)
        open_depth=closed_depth.copy();open_depth[35:65,38:62]=5.
        leaf={'id':'closed-1','component':'door_leaf','state':'closed_hypothesis',
              'current_depth_verified':True,
              'frame_outline_3d':[[-.4,.5,2.],[-.4,-.5,2.],[.4,-.5,2.],[.4,.5,2.]]}
        frame={'received_at':9.9,'capture_pose':[0.,0.,0.],'doors':[],'door_candidates':[leaf]}
        mapping=SimpleNamespace(
            lock=threading.RLock(),
            memory=SimpleNamespace(lock=threading.RLock(),latest_pose=[0.,0.,0.]),
            detection_preview=frame,detection_frames=deque([frame]),
            packet=(np.zeros((100,100,3),np.uint8),closed_depth,k,np.eye(4),1.,9.95))
        self.assertEqual(len(door_camera_view(mapping,10.)['door_candidates']),1)
        mapping.packet=(np.zeros((100,100,3),np.uint8),open_depth,k,np.eye(4),2.,9.98)
        self.assertEqual(door_camera_view(mapping,10.)['door_candidates'],[])

        # 4. SLAM loop-closure pose shift rebases stored frame_outline_3d cleanly.
        anchored={'id':'portal-1','x':0.,'y':0.,'yaw':0.,'width_m':1.,
                  'frame_outline_3d':[[-.4,.5,2.],[-.4,-.5,2.],[.4,-.5,2.],[.4,.5,2.]],
                  'slam_anchor':{'id':7,'pose':{'x':0.,'y':0.,'yaw':0.}},
                  'anchor_pose':{'x':0.,'y':0.,'yaw':0.}}
        shifted_tf=np.eye(4);shifted_tf[0,3]=.5
        shifted_pkt=(np.zeros((100,100,3),np.uint8),closed_depth,k,shifted_tf,3.,9.98)
        poses={7:{'x':.5,'y':0.,'yaw':0.}}
        rebased=project_measured_doors([{'received_at':9.5,'doors':[anchored]}],shifted_pkt,10.,poses=poses)
        self.assertEqual(len(rebased),1)

        # 5. Model provenance derives from configured weights rather than hardcoding yolo11n.
        mem=VisitMemory();rgbd_map=RGBDMap()
        with patch.dict('os.environ',{'NARA_OBJECT_YOLO_WEIGHTS':'/tmp/custom_objects_v2.pt'}):
            det=ObjectPreviewDetector()
            self.assertEqual(det.model_name,'custom_objects_v2')
            kf=record_detector_view(mem,rgbd_map,shifted_pkt,capture(0.,1.),[],b'jpeg')
        self.assertEqual(kf['model'],'custom_objects_v2')
        self.assertIn('custom_objects_v2',kf['description'])

    def _render_corridor_scene(self,*,corridor_half_w=.9,door_x=5.5,door_w=1.2,
                               room_depth=4.0,wall_thick=0.0,recessed_left_m=None,
                               white_on_white=True,cam_x=0.0,pitch_deg=0.0):
        import math
        h,w=480,640;fx=fy=224.;cx,cy=320.,240.
        k=np.array([[fx,0.,cx],[0.,fy,cy],[0.,0.,1.]])
        r0=np.array([[0.,0.,1.],[-1.,0.,0.],[0.,-1.,0.]])
        p=math.radians(pitch_deg)
        ry=np.array([[math.cos(p),0.,math.sin(p)],[0.,1.,0.],[-math.sin(p),0.,math.cos(p)]])
        tf=np.eye(4);tf[:3,:3]=ry@r0;tf[:3,3]=[cam_x,0.,1.6]
        vv,uu=np.mgrid[:h,:w]
        rays_opt=np.stack([(uu-cx)/fx,(vv-cy)/fy,np.ones_like(uu,dtype=float)],axis=-1)
        rays_map=rays_opt@tf[:3,:3].T;orig=tf[:3,3]
        x0,x1=door_x-door_w/2.,door_x+door_w/2.

        def plane_y(y_val,sign):
            denom=rays_map[...,1]
            valid=(denom*sign)>1e-6
            return np.where(valid,(y_val-orig[1])/np.where(valid,denom,sign),np.inf)

        t_l=plane_y(corridor_half_w,1.)
        t_r=plane_y(-corridor_half_w,-1.)
        p_l=orig+np.where(np.isfinite(t_l),t_l,0.)[...,None]*rays_map
        p_r=orig+np.where(np.isfinite(t_r),t_r,0.)[...,None]*rays_map
        in_dl=(t_l>.25)&(p_l[...,0]>x0)&(p_l[...,0]<x1)&(p_l[...,2]>=0.)&(p_l[...,2]<=2.2)
        in_dr=(t_r>.25)&(p_r[...,0]>x0)&(p_r[...,0]<x1)&(p_r[...,2]>=0.)&(p_r[...,2]<=2.2)
        t_l_bg=plane_y(corridor_half_w+room_depth,1.)
        t_r_bg=plane_y(-(corridor_half_w+room_depth),-1.)
        if recessed_left_m is not None:
            t_leaf=plane_y(corridor_half_w+recessed_left_m,1.)
            p_leaf=orig+np.where(np.isfinite(t_leaf),t_leaf,0.)[...,None]*rays_map
            on_leaf=in_dl&(t_leaf>t_l)&(p_leaf[...,0]>x0+.02)&(p_leaf[...,0]<x1-.02)&(p_leaf[...,2]>=0.)&(p_leaf[...,2]<=2.2)
            t_l_bg=np.where(on_leaf,t_leaf,t_l_bg)
        t_l_eff=np.where(in_dl,t_l_bg,t_l)
        t_r_eff=np.where(in_dr,t_r_bg,t_r)

        # Optional perpendicular far-jamb inner return faces for thick walls.
        t_ret_l=np.full((h,w),np.inf);t_ret_r=np.full((h,w),np.inf)
        if wall_thick>0.:
            valid_x=rays_map[...,0]>1e-6
            t_x1=np.where(valid_x,(x1-orig[0])/np.where(valid_x,rays_map[...,0],1.),np.inf)
            p_x1=orig+np.where(np.isfinite(t_x1),t_x1,0.)[...,None]*rays_map
            on_ret_l=in_dl&(t_x1>t_l)&(p_x1[...,1]>=corridor_half_w)&(p_x1[...,1]<=corridor_half_w+wall_thick)&(p_x1[...,2]>=0.)&(p_x1[...,2]<=2.2)
            on_ret_r=in_dr&(t_x1>t_r)&(p_x1[...,1]<=-corridor_half_w)&(p_x1[...,1]>=-(corridor_half_w+wall_thick))&(p_x1[...,2]>=0.)&(p_x1[...,2]<=2.2)
            t_ret_l=np.where(on_ret_l,t_x1,np.inf)
            t_ret_r=np.where(on_ret_r,t_x1,np.inf)

        valid_end=rays_map[...,0]>1e-6
        t_end=np.where(valid_end,(door_x+10.-orig[0])/np.where(valid_end,rays_map[...,0],1.),np.inf)
        valid_f=rays_map[...,2]<-1e-6
        t_floor=np.where(valid_f,(0.-orig[2])/np.where(valid_f,rays_map[...,2],-1.),np.inf)
        valid_c=rays_map[...,2]>1e-6
        t_ceil=np.where(valid_c,(3.-orig[2])/np.where(valid_c,rays_map[...,2],1.),np.inf)
        depth=np.minimum.reduce([t_l_eff,t_r_eff,t_ret_l,t_ret_r,t_end,t_floor,t_ceil]).astype(np.float32)
        depth[depth<=.25]=np.nan
        rgb=np.full((h,w,3),235,np.uint8)
        if not white_on_white:
            rgb[in_dl|in_dr]=[120,125,130]
        return rgb,depth,k,tf

    def test_oblique_wall_corner_merge_and_cluttered_header_are_symmetric(self):
        import cv2
        rgb=np.full((480,640,3),180,np.uint8);color=(55,55,55)
        # Left oblique doorway: near jamb merges upward into a corridor wall corner
        # at y=140 while the true diagonal lintel joins at y=168 -> y=184, with
        # dense vertical interior bars cluttering the header band.
        cv2.rectangle(rgb,(205,140),(211,314),color,-1)
        cv2.rectangle(rgb,(246,184),(249,282),color,-1)
        cv2.line(rgb,(206,168),(248,184),color,2)
        for rx in (215,221,227,233,239):
            cv2.line(rgb,(rx,178),(rx,278),(90,90,90),2)

        for flipped in (False,True):
            img=rgb[:,::-1].copy() if flipped else rgb
            with self.subTest(flipped=flipped):
                proposals=frame_proposals(img,'edges')
                self.assertTrue(proposals,'Oblique doorway with wall-corner merge and header clutter must be proposed')
                best=proposals[0]
                # Clamped frame_bbox top must stay near the recovered lintel (~168/480=0.35),
                # not inflated up to the wall corner (140/480=0.29).
                self.assertGreaterEqual(best['frame_bbox'][1],.33)
                self.assertLessEqual(best['frame_bbox'][1],.38)

    def test_oblique_corridor_depth_jambs_shallow_rooms_and_zero_false_positives(self):
        import math
        from nara_door_vision import depth_jamb_proposals

        # 1. White-on-white corridors (narrow 1.8 m at 5.5 m AND 3.7 m corridor at 6.9 m,
        #    far jamb up to ~7.7 m > legacy 6.0 m cap): both side doorways detected,
        #    ZERO cross-corridor bogus pairs despite 3.0 m ceiling!
        for half_w,door_x,door_w in ((.9,5.5,1.3),(1.85,6.9,1.6)):
            with self.subTest(half_w=half_w,door_x=door_x):
                rgb,depth,k,tf=self._render_corridor_scene(corridor_half_w=half_w,door_x=door_x,door_w=door_w,room_depth=4.,white_on_white=True)
                self.assertEqual(frame_proposals(rgb,'edges'),[])
                dp=depth_jamb_proposals(depth,k=k,transform=tf)
                self.assertGreaterEqual(len(dp),2)
                doors=detect_doors(rgb,depth,k,tf)
                self.assertEqual(len(doors),2,doors)
                for door in doors:
                    self.assertAlmostEqual(abs(door['y']),half_w,delta=.15)
                    self.assertAlmostEqual(door['x'],door_x,delta=.25)
                    self.assertAlmostEqual(door['width_m'],door_w,delta=.20)
                    self.assertEqual(door['state'],'unknown')
                    self.assertEqual(door['view_regime'],'oblique_or_far')
                    self.assertTrue(door['needs_frontal_inspection'])
                    self.assertGreater(door['incidence_deg'],65.)
                    self.assertGreater(door['range_m'],5.)

        # 2. Oblique doorways opening into a SHALLOW 0.7 m room (interior optical Z < far-jamb optical Z):
        #    3D plane-normal interior clearance passes while flush closed walls remain rejected.
        rgb,depth,k,tf=self._render_corridor_scene(corridor_half_w=.9,door_x=5.5,door_w=1.3,room_depth=.7,white_on_white=True)
        shallow_doors=detect_doors(rgb,depth,k,tf)
        self.assertEqual(len(shallow_doors),2)
        rgb_closed,depth_closed,k,tf=self._render_corridor_scene(corridor_half_w=.9,door_x=5.5,door_w=1.3,room_depth=0.,white_on_white=True)
        self.assertEqual(detect_doors(rgb_closed,depth_closed,k,tf),[])

        # 3. Adversarial negative controls: 65/75/80 deg oblique planar walls up to 7.5 m & freestanding box pairs.
        h,w=480,640;vv,uu=np.mgrid[:h,:w]
        white=np.full((h,w,3),235,np.uint8)
        for ang in (65.,75.,80.):
            for z0 in (2.5,5.5,7.5):
                oblique=(z0/(1.+((uu-320.)/224.)*math.tan(math.radians(ang)))).astype(np.float32)
                oblique[oblique<=.25]=np.nan
                self.assertEqual(detect_doors(white,oblique,k,tf),[],(ang,z0))
        rays_opt=np.stack([(uu-320.)/224.,(vv-240.)/224.,np.ones_like(uu,dtype=float)],axis=-1)
        rays_map=rays_opt@tf[:3,:3].T;orig=tf[:3,3]
        for box_h in (.8,1.8):
            t_bg=np.where(rays_map[...,0]>1e-6,(8.-orig[0])/np.where(rays_map[...,0]>1e-6,rays_map[...,0],1.),np.inf)
            t_box=np.where(rays_map[...,0]>1e-6,(3.-orig[0])/np.where(rays_map[...,0]>1e-6,rays_map[...,0],1.),np.inf)
            p_box=orig+np.where(np.isfinite(t_box),t_box,0.)[...,None]*rays_map
            b1=(t_box>.25)&(p_box[...,1]>=-1.4)&(p_box[...,1]<=-.6)&(p_box[...,2]>=0.)&(p_box[...,2]<=box_h)
            b2=(t_box>.25)&(p_box[...,1]>=.6)&(p_box[...,1]<=1.4)&(p_box[...,2]>=0.)&(p_box[...,2]<=box_h)
            self.assertEqual(detect_doors(white,np.where(b1|b2,t_box,t_bg).astype(np.float32),k,tf),[],box_h)

    def test_oblique_thick_jamb_unskew_flags_recessed_surface_and_visual_geometry_range(self):
        import math
        from nara_place_geometry import visual_door_geometry

        # Thick (0.30 m) oblique corridor walls at x=5.0 m: right doorway open,
        # left doorway blocked by a recessed leaf behind the 0.30 m jamb (0.45 m
        # behind the corridor face, inside the 0.60 m slab).
        rgb,depth,k,tf=self._render_corridor_scene(
            corridor_half_w=1.85,door_x=5.0,door_w=1.65,room_depth=4.5,
            wall_thick=.30,recessed_left_m=.45,white_on_white=True,pitch_deg=5.5,
        )
        with patch.dict('os.environ',{'NARA_DOOR_PROFILE':'edges','NARA_DOOR_YOLO_WEIGHTS':''}):
            detector=DoorVisionDetector()
            doors=detector.detect(rgb,depth,k,tf)
        self.assertEqual(len(doors),2,doors)
        left_door=next(d for d in doors if d['y']>0)
        right_door=next(d for d in doors if d['y']<0)
        self.assertAlmostEqual(abs(math.degrees(left_door['yaw'])),90.,delta=3.5)
        self.assertAlmostEqual(abs(math.degrees(right_door['yaw'])),90.,delta=3.5)
        self.assertTrue(left_door.get('blocking_surface_measured'))
        self.assertFalse(right_door.get('blocking_surface_measured',False))
        self.assertEqual(len(detector.blocked_frames),1)

        # visual_door_geometry measures far oblique jambs at 7.5 m without strip
        # contamination and fails closed beyond max_depth_m (8.5 m).
        rgb_far,depth_far,k_far,tf_far=self._render_corridor_scene(
            corridor_half_w=1.85,door_x=6.8,door_w=1.65,room_depth=4.5,white_on_white=True,
        )
        far_doors=detect_doors(rgb_far,depth_far,k_far,tf_far)
        self.assertEqual(len(far_doors),2)
        too_far=np.full((240,320),9.0,dtype=np.float32)
        k_s=np.array([[220.,0.,160.],[0.,220.,120.],[0.,0.,1.]])
        tf_s=np.array([[0.,0.,1.,0.],[-1.,0.,0.,0.],[0.,-1.,0.,1.2],[0.,0.,0.,1.]])
        self.assertIsNone(visual_door_geometry({'bbox':[.3,.1,.7,.9]},too_far,k_s,tf_s))

    def test_oblique_to_frontal_approach_merges_into_same_portal_id(self):
        import math
        from nara_place_geometry import compatible_portal_geometry,matching_portals

        mem=VisitMemory(map_id='oblique-approach')
        oblique_far={
            'x':11.82,'y':-1.80,'z':1.15,'yaw':math.radians(78.),'width_m':1.58,
            'kind':'visual_rgbd_door','source':'opencv_rgbd_edges','state':'unknown',
            'incidence_deg':72.0,'range_m':6.8,'view_regime':'oblique_or_far','needs_frontal_inspection':True,
            'frame_outline_3d':[[11.02,-1.80,0.],[11.02,-1.80,2.2],[12.62,-1.80,2.2],[12.62,-1.80,0.]],
        }
        oblique_mid={
            'x':11.93,'y':-1.88,'z':1.15,'yaw':math.radians(87.),'width_m':1.68,
            'kind':'visual_rgbd_door','source':'opencv_rgbd_edges','state':'unknown',
            'incidence_deg':45.0,'range_m':3.6,'view_regime':'oblique_or_far','needs_frontal_inspection':True,
            'frame_outline_3d':[[11.09,-1.88,0.],[11.09,-1.88,2.2],[12.77,-1.88,2.2],[12.77,-1.88,0.]],
        }
        frontal_close={
            'x':12.00,'y':-2.02,'z':1.15,'yaw':math.radians(90.),'width_m':1.78,
            'kind':'visual_rgbd_door','source':'opencv_rgbd_edges','state':'unknown',
            'incidence_deg':0.0,'range_m':2.0,'view_regime':'frontal_close','needs_frontal_inspection':False,
            'frame_outline_3d':[[11.11,-2.02,0.],[11.11,-2.02,2.2],[12.89,-2.02,2.2],[12.89,-2.02,0.]],
        }
        for idx,(obs,cx) in enumerate(((oblique_far,5.3),(oblique_mid,9.2),(frontal_close,12.0)),1):
            cap={'x':cx,'y':0.,'yaw':0.,'stamp_s':float(idx),'frame_id':'map'}
            mem.track_pose((cx,0.,0.),None,cap,float(idx))
            mem.register_doors([obs],cap,f'view-{idx}')
        self.assertEqual(len(mem.portals),1,'Approaching 72 deg oblique -> 0 deg frontal must preserve one portal ID')
        self.assertEqual(mem.portals[0]['id'],'portal-1')
        self.assertEqual(mem.portals[0]['tracking_status'],'confirmed')
        self.assertEqual(mem.portals[0]['evidence_ids'],['view-1','view-2','view-3'])

        # Opposite corridor wall and perpendicular doors remain distinct portals.
        opposite_wall={**frontal_close,'y':2.02,'yaw':math.radians(-90.)}
        perpendicular={**frontal_close,'yaw':0.}
        self.assertFalse(compatible_portal_geometry(opposite_wall,mem.portals[0]))
        self.assertFalse(compatible_portal_geometry(perpendicular,mem.portals[0]))
        self.assertEqual(len(matching_portals(frontal_close,mem.portals,'map')),1)

    def test_archived_corridor_packets_detect_both_doorways_symmetrically(self):
        import math
        from nara_door_vision import depth_jamb_proposals

        session=Path(__file__).resolve().parents[1]/'evidence/maps-door-lab-20261204/sessions/0c24d0c4469a4607a5d53a68afb299a0'
        if not (session/'view-7.npz').is_file():
            self.skipTest('Archived corridor session packets not present')
        with patch.dict('os.environ',{'NARA_DOOR_PROFILE':'edges','NARA_DOOR_YOLO_WEIGHTS':''}):
            detector=DoorVisionDetector()
            for name in ('view-5.npz','view-7.npz','view-8.npz'):
                path=session/name
                if not path.is_file():
                    continue
                with self.subTest(packet=name), np.load(path) as data:
                    rgb,depth,k,tf=data['rgb'],data['depth'],data['k'],data['transform']
                    doors=detector.detect(rgb,depth,k,tf)
                    self.assertEqual(len(doors),2,f'{name} must detect both left and right corridor doorways')
                    left_door=next(d for d in doors if d['y']>0)
                    right_door=next(d for d in doors if d['y']<0)
                    for door in (left_door,right_door):
                        self.assertEqual(door['state'],'unknown')
                        self.assertEqual(door['view_regime'],'oblique_or_far')
                        self.assertTrue(door['needs_frontal_inspection'])
                        self.assertAlmostEqual(abs(math.degrees(door['yaw'])),90.,delta=3.)
                        self.assertGreaterEqual(door['width_m'],1.55)
                        self.assertLessEqual(door['width_m'],1.95)
                    self.assertFalse(right_door.get('blocking_surface_measured',False))
                    if name in {'view-7.npz','view-8.npz'}:
                        self.assertTrue(left_door.get('blocking_surface_measured'))
                        self.assertEqual(len(detector.blocked_frames),1)
                        # Both RGB-edge and depth-only proposal paths independently recover both doorways.
                        self.assertEqual(len(detect_doors(rgb,depth,k,tf,proposals=frame_proposals(rgb,'edges'))),2)
                        self.assertEqual(len(detect_doors(rgb,depth,k,tf,proposals=depth_jamb_proposals(depth,k=k,transform=tf))),2)


class RoomEventTests(unittest.TestCase):
    def confirmed(self,memory):
        doors=detect_doors(*camera())
        memory.register_doors(doors,capture(1.2,1.),'cv-1')
        memory.register_doors(doors,capture(1.4,1.4),'cv-2')

    def track(self,memory,x,stamp,y=0.):
        memory.track_pose((x,y,0.),None,{'frame_id':'map'},stamp)

    def test_only_crossing_emits_once_and_return_reuses_original_room(self):
        m=VisitMemory(map_id='fixture');self.track(m,1.2,1.);origin=m.active_region
        self.confirmed(m);self.track(m,1.5,1.6)
        self.assertEqual(m.drain_room_events(),[])
        self.track(m,2.6,2.6);events=m.drain_room_events()
        self.assertEqual(len(events),1);event=events[0]
        self.assertEqual(event['event'],EVENT_ROOM_TRANSITION)
        self.assertEqual(event['from_region_id'],origin)
        self.assertNotEqual(event['target_region_id'],origin)
        self.assertEqual(event['source'],'vision_rgbd');self.assertAlmostEqual(event['width_m'],.9)
        self.assertEqual(m.drain_room_events(),[])
        self.track(m,2.8,3.);self.assertEqual(m.drain_room_events(),[])
        self.track(m,1.4,4.);back=m.drain_room_events()[0]
        self.assertEqual(back['target_region_id'],origin);self.assertNotEqual(back['event_id'],event['event_id'])
        self.assertEqual(len(m.regions),2)

    def test_single_frame_jitter_and_crossing_outside_gap_emit_nothing(self):
        m=VisitMemory();self.track(m,1.4,1.)
        m.register_doors(detect_doors(*camera()),capture(1.4,1.),'only-frame')
        self.track(m,2.6,2.);self.assertEqual(m.drain_room_events(),[])
        m=VisitMemory();self.confirmed(m)
        for i,x in enumerate((1.8,2.1,1.9,2.2)):self.track(m,x,2.+i)
        self.assertEqual(m.drain_room_events(),[])
        m=VisitMemory();self.confirmed(m);self.track(m,1.4,2.,y=2.);self.track(m,2.6,3.,y=2.)
        self.assertEqual(m.drain_room_events(),[])

    def test_stale_or_invalid_pose_cannot_rewind_visit_history(self):
        m=VisitMemory();self.track(m,1.4,1.);self.confirmed(m);self.track(m,2.6,3.)
        m.drain_room_events();current=m.active_region;stamp=m.current_stamp
        self.track(m,1.4,2.);self.track(m,float('nan'),4.)
        self.assertEqual(m.current_stamp,stamp);self.assertEqual(m.active_region,current)
        self.assertEqual(m.drain_room_events(),[])

    def test_stale_portal_does_not_create_a_second_room(self):
        m=VisitMemory();self.track(m,1.4,1.);self.confirmed(m)
        self.track(m,1.4,30.);self.track(m,2.6,31.)
        self.assertEqual(m.drain_room_events(),[])

    def test_saved_event_is_not_republished_after_restart(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'observations.json'
            m=VisitMemory(path,'test');self.track(m,1.4,1.);self.confirmed(m);self.track(m,2.6,2.)
            events=m.drain_room_events();self.assertEqual(len(events),1)
            saved=json.loads(path.read_text());self.assertEqual(saved['crossing_events'][0]['event_id'],events[0]['event_id'])
            restored=VisitMemory(path,'test',autoload=True)
            self.assertEqual(restored.drain_room_events(),[])

    def test_runtime_publishes_json_event_without_lidar_grid_or_llm(self):
        mapping=MappingService.__new__(MappingService)
        mapping.lock=threading.RLock();mapping.suspended=False;mapping.generation=1
        mapping.persistence_status={'localization':'current_session'}
        mapping.memory=VisitMemory();mapping.fixed_frame='map';mapping.tf=Mock()
        mapping.room_events_pub=Mock();mapping.status={};mapping._schedule_summary=Mock()
        # Explicitly no navigation adapter or /scan state on this fake node.
        clock=SimpleNamespace(now=lambda:Time.from_msg(Time(seconds=2.).to_msg()))
        mapping.node=SimpleNamespace(robot_codename='alfa',get_clock=lambda:clock)
        rotation=SimpleNamespace(x=0.,y=0.,z=0.,w=1.)
        translation=SimpleNamespace(x=1.4,y=0.,z=0.)
        tf=SimpleNamespace(header=SimpleNamespace(stamp=Time(seconds=1.).to_msg()),
                           transform=SimpleNamespace(rotation=rotation,translation=translation))
        mapping.tf.lookup_transform.return_value=tf
        mapping._track_visits();self.confirmed(mapping.memory)
        tf.header.stamp=Time(seconds=2.).to_msg();translation.x=2.6
        mapping._track_visits();mapping._track_visits()
        mapping.room_events_pub.publish.assert_called_once()
        event=json.loads(mapping.room_events_pub.publish.call_args.args[0].data)
        self.assertEqual(event['event'],EVENT_ROOM_TRANSITION)
        mapping._schedule_summary.assert_not_called() # no prior visual history to summarize
        # Reset generation cannot deliver events from the old map.
        mapping._emit_room_transitions(mapping.memory,0)
        mapping.room_events_pub.publish.assert_called_once()


class FloatingWallSignRejectionTests(unittest.TestCase):
    """Calibrated 3D floor-reach rejects wall posters, signs, and bulletin boards without sim cheats."""

    @staticmethod
    def _corridor_wall_with_floating_posters():
        """Ray-trace a flat corridor wall at y = -1.90 m with a floating poster/sign and bulletin board."""
        h, w = 480, 640
        fx = fy = 224.06693137
        cx, cy = 320.0, 240.0
        k = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=float)
        tf = np.array([
            [0.0, 0.0, 1.0, 1.4],
            [-1.0, 0.0, 0.0, 0.0],
            [0.0, -1.0, 0.0, 1.60],
            [0.0, 0.0, 0.0, 1.0],
        ], dtype=float)
        vv, uu = np.mgrid[0:h, 0:w].astype(float)
        rays_w = np.stack(((uu - cx) / fx, (vv - cy) / fy, np.ones_like(uu)), axis=-1) @ tf[:3, :3].T
        origin = tf[:3, 3]
        depth = np.full((h, w), 12.0, dtype=np.float64)
        rgb = np.full((h, w, 3), 185, dtype=np.uint8)
        for y_wall in (-1.90, 1.90):
            with np.errstate(divide='ignore', invalid='ignore'):
                t = (y_wall - origin[1]) / rays_w[..., 1]
            mask = np.isfinite(t) & (t > 0.3) & (t < depth)
            ys, xs = np.nonzero(mask)
            tv = t[ys, xs]
            px = origin[0] + tv * rays_w[ys, xs, 0]
            pz = origin[2] + tv * rays_w[ys, xs, 2]
            in_wall = (px >= 1.5) & (px <= 12.0) & (pz >= 0.0) & (pz <= 3.0)
            ys, xs, tv, px, pz = ys[in_wall], xs[in_wall], tv[in_wall], px[in_wall], pz[in_wall]
            depth[ys, xs] = tv
            rgb[ys, xs] = (178, 180, 182)
            if y_wall > 0:
                # Left wall scientific poster floating at z in [1.03, 1.95], x in [3.08, 3.87].
                poster = (px >= 3.08) & (px <= 3.87) & (pz >= 1.03) & (pz <= 1.95)
                rgb[ys[poster], xs[poster]] = (35, 35, 45)
                inner = (px >= 3.16) & (px <= 3.79) & (pz >= 1.12) & (pz <= 1.86)
                rgb[ys[inner], xs[inner]] = (225, 225, 230)
            else:
                # Right wall blue accessibility sign at z in [1.07, 2.24], x in [3.10, 3.88].
                sign = (px >= 3.10) & (px <= 3.88) & (pz >= 1.07) & (pz <= 2.24)
                rgb[ys[sign], xs[sign]] = (24, 72, 168)
                # Right wall wooden bulletin board at z in [1.03, 1.99], x in [4.50, 5.57].
                board = (px >= 4.50) & (px <= 5.57) & (pz >= 1.03) & (pz <= 1.99)
                rgb[ys[board], xs[board]] = (128, 76, 36)
                paper = (px >= 4.65) & (px <= 5.42) & (pz >= 1.18) & (pz <= 1.84)
                rgb[ys[paper], xs[paper]] = (220, 210, 155)
        return rgb, depth, k, tf

    def test_floating_posters_signs_and_bulletin_boards_are_never_doors_or_blocked_frames(self):
        from nara_closed_doors import surface_support
        from nara_place_geometry import visual_door_geometry

        rgb, depth, k, tf = self._corridor_wall_with_floating_posters()
        with patch.dict('os.environ', {'NARA_DOOR_PROFILE': 'edges', 'NARA_DOOR_YOLO_WEIGHTS': ''}):
            detector = DoorVisionDetector()
            doors = detector.detect(rgb, depth, k, tf)
        self.assertEqual(doors, [])
        self.assertEqual(detector.visual_candidates, [])
        self.assertEqual(detector.blocked_frames, [])
        # Direct checks on exact floating poster/sign bounding boxes.
        for bbox in ([0.141, 0.390, 0.247, 0.565], [0.802, 0.317, 0.939, 0.569]):
            self.assertIsNone(visual_door_geometry({'bbox': bbox, 'component': 'door_frame'}, depth, k, tf))
            self.assertIsNone(surface_support(depth, k, tf, bbox))

    def test_bottom_clipped_close_door_still_passes_floor_reach_geometry(self):
        from nara_closed_doors import surface_support
        from nara_place_geometry import visual_door_geometry

        h, w = 240, 320
        k = np.array([[180.0, 0.0, 160.0], [0.0, 180.0, 120.0], [0.0, 0.0, 1.0]], dtype=float)
        # Camera pitched slightly up at close range so the doorway bottom exits below v=0.95 (clipped).
        tf = np.array([
            [0.0, 0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0, 0.0],
            [0.0, -1.0, 0.0, 1.60],
            [0.0, 0.0, 0.0, 1.0],
        ], dtype=float)
        depth = np.full((h, w), 1.5, dtype=float)
        bbox = [0.15, 0.05, 0.85, 0.96]
        self.assertIsNotNone(visual_door_geometry({'bbox': bbox, 'component': 'door_frame'}, depth, k, tf))
        self.assertIsNotNone(surface_support(depth, k, tf, bbox))
