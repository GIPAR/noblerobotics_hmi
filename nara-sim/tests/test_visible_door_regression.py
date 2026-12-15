"""Regressions from the operator's two-jamb dialogue, without motor authority."""
import json
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch
import numpy as np
from backend.agent.intent import parse_robot_intent
from backend.agent.context import observed_context
from nara_visit_memory import VisitMemory
from nara_detection_preview import project_measured_doors
from nara_detection_preview import bind_door_ids,door_camera_view,separate_partial_apertures
from backend.agent.context import current_door_observations


def tool(name, arguments):
    reply=Mock()
    reply.json.return_value={'message':{'tool_calls':[{'function':{'name':name,'arguments':arguments}}]}}
    return reply


class VisibleDoorRegression(unittest.TestCase):
    def test_simulated_door_state_requires_current_depth_through_a_confirmed_portal(self):
        now = time.monotonic()
        portal = {'id':'portal-1','x':2.,'y':0.,'yaw':0.,'frame_id':'map',
                  'width_m':1.8,'tracking_status':'confirmed','bbox':[.3,.1,.7,.9]}
        frame = {'received_at':now,'capture_pose':[0.,0.,0.],'doors':[portal],
                 'door_candidates':[]}
        mapping = SimpleNamespace(
            lock=threading.RLock(), detection_preview=frame, fixed_frame='map',
            suspended=False, store=SimpleNamespace(manifest={'map_id':'test-map'}),
            memory=SimpleNamespace(lock=threading.RLock(),latest_pose=[0.,0.,0.]))
        snapshot = {'sensor_age_s':.1,'frame_id':'map','persistence':{'map_id':'test-map'},
                    'semantic_memory':{'last_visit_pose':[0.,0.,0.],'portals':[portal]}}
        k = np.array([[110.,0.,160.],[0.,110.,120.],[0.,0.,1.]])
        transform = np.array([[0.,0.,1.,0.],[-1.,0.,0.,0.],[0.,-1.,0.,.95],[0.,0.,0.,1.]])
        for mode, distance, age, state, expected in (
            ('1', 4., .1, 'unknown', 'open_measured'),
            ('1', 2.30, .1, 'unknown', 'opening_uncertain'),
            ('1', 4., .95, 'unknown', 'opening_uncertain'),
            ('1', 4., .1, 'closed_hypothesis', 'closed_hypothesis'),
            ('0', 4., .1, 'unknown', 'opening_uncertain'),
        ):
            with self.subTest(mode=mode, distance=distance, age=age, state=state):
                mapping.packet = (None,np.full((240,320),distance),k,transform,5.,now-age)
                frame['doors'] = [{**portal,'state':state}]
                with patch.dict('os.environ', {'NARA_SIM_OPAQUE_DEPTH_APERTURES':mode}):
                    with patch('nara_detection_preview.door_camera_view',return_value=frame):
                        observation, = current_door_observations(mapping,snapshot)
                self.assertEqual(observation['state'],expected)
                if expected == 'open_measured':
                    self.assertEqual(observation['aperture_intervals_m'],[(-.9,.9)])

    def test_glass_leaf_and_provisional_jamb_at_the_same_pixels_are_one_dialogue_option(self):
        left={'id':'jamb-left','x':2.925,'y':2.37,'frame_id':'map',
              'bbox':[.0523,.3458,.4094,.7458],'frame_geometry_status':'jamb_depth_measured'}
        jamb={'id':'jamb-front','x':2.982,'y':.0079,'frame_id':'map',
              'bbox':[.418,.4314,.5789,.7354],'frame_geometry_status':'jamb_depth_measured'}
        leaf={'id':'closed-glass','bbox':[.4093,.4145,.5845,.7237],
              'current_depth_verified':True,'state':'unknown_hypothesis'}
        record={'id':'closed-glass','frame_id':'map','position':[2.9829,.0226,1.1597],
                'capture_pose':{'x':0.,'y':0.,'yaw':0.},'semantic_age_s':.5,
                'kind':'unknown','state':'unknown_hypothesis'}
        mapping=SimpleNamespace(lock=threading.RLock(),detection_preview={})
        snapshot={'sensor_age_s':.1,'frame_id':'map','semantic_memory':{'last_visit_pose':[0.,0.,0.]},'closed_doors':[record]}
        for candidates,expected in (([left,jamb,leaf],{'jamb-left','closed-glass'}),
                                     ([left,jamb,{**jamb,'id':'jamb-other'},leaf],{'jamb-left','jamb-front','jamb-other','closed-glass'}),
                                     ([left,jamb,{**leaf,'current_depth_verified':False}],{'jamb-left','jamb-front'})):
            with patch('nara_detection_preview.door_camera_view',return_value={'doors':[],'door_candidates':candidates}):
                result=current_door_observations(mapping,snapshot)
            self.assertEqual({d['id'] for d in result},expected)
            self.assertTrue(all(d['traversable'] is False for d in result))

    def test_measured_jambs_with_unknown_leaf_are_not_reported_as_open(self):
        now=time.monotonic()
        door={'id':'portal-1','x':2.,'y':0.,'frame_id':'map','width_m':1.2,
              'bbox':[.3,.1,.7,.9],'state':'unknown','leaf_state':'unknown'}
        frame={'received_at':now,'capture_pose':[0.,0.,0.],'doors':[door],'door_candidates':[]}
        mapping=SimpleNamespace(lock=threading.RLock(),memory=SimpleNamespace(lock=threading.RLock(),latest_pose=[0.,0.,0.]),detection_preview=frame)
        snapshot={'sensor_age_s':.1,'frame_id':'map','semantic_memory':{'last_visit_pose':[0.,0.,0.]}}
        result=current_door_observations(mapping,snapshot)
        self.assertEqual(len(result),1)
        self.assertNotEqual(result[0]['state'],'open_measured')
        self.assertFalse(result[0]['traversable'])

    def test_legacy_open_label_on_camera_geometry_does_not_confirm_leaf(self):
        now=time.monotonic()
        door={'id':'portal-1','x':2.,'y':0.,'frame_id':'map','width_m':1.2,
              'bbox':[.3,.1,.7,.9],'state':'open','leaf_state':'unknown'}
        frame={'received_at':now,'capture_pose':[0.,0.,0.],'doors':[door],'door_candidates':[]}
        mapping=SimpleNamespace(lock=threading.RLock(),memory=SimpleNamespace(lock=threading.RLock(),latest_pose=[0.,0.,0.]),detection_preview=frame)
        snapshot={'sensor_age_s':.1,'frame_id':'map','semantic_memory':{'last_visit_pose':[0.,0.,0.]}}
        result=current_door_observations(mapping,snapshot)
        self.assertEqual(result[0]['state'],'opening_uncertain')
        self.assertFalse(result[0]['traversable'])

    def test_unknown_leaf_preview_never_dispatches_crossing_from_free_map(self):
        from backend.agent.graph import NaraAgentSystem
        from backend.agent.state import RobotAction
        now=time.monotonic()
        door={'id':'portal-1','x':2.,'y':0.,'frame_id':'map','width_m':1.2,
              'bbox':[.3,.1,.7,.9],'state':'unknown','leaf_state':'unknown'}
        frame={'received_at':now,'capture_pose':[0.,0.,0.],'doors':[door],'door_candidates':[]}
        snapshot={'sensor_age_s':.1,'frame_id':'map','persistence':{},
                  'semantic_memory':{'last_visit_pose':[0.,0.,0.],'portals':[door]}}
        mapping=SimpleNamespace(lock=threading.RLock(),memory=SimpleNamespace(lock=threading.RLock(),latest_pose=[0.,0.,0.]),
            detection_preview=frame,snapshot=Mock(return_value=snapshot),request_event=Mock(return_value=False))
        nav=SimpleNamespace(active=False,send_nav2_goal=Mock())
        agent=NaraAgentSystem.__new__(NaraAgentSystem)
        agent.ros_node=SimpleNamespace(mapping=mapping,navigation=nav,stop_requested=False,motion_epoch=1)
        agent.exploration=SimpleNamespace(active=False)
        state={'action_plan':RobotAction(action_type='cross_door',target_id='portal-1',explanation='Atravessar'),
               'motion_epoch':1}
        reply=agent.node_cross_door(state)['execution_result']
        nav.send_nav2_goal.assert_not_called()
        self.assertIn('não confirmei',reply)

    def test_default_edge_detector_reaches_visit_memory_and_confirms(self):
        memory=VisitMemory()
        door={'x':2.,'y':-1.,'yaw':0.,'z':1.,'width_m':1.2,
              'kind':'visual_rgbd_door','source':'opencv_rgbd_edges','state':'open'}
        for stamp in (1.,1.5):
            memory.register_doors([door],{'x':0.,'y':0.,'yaw':0.,'stamp_s':stamp,'frame_id':'map'},str(stamp))
        self.assertEqual(len(memory.portals),1)
        self.assertEqual(memory.portals[0]['tracking_status'],'confirmed')

    def test_wrong_corridor_tool_reinterpreted_once_without_inventing_ordinal(self):
        context={'visible_portals':[{'id':'right','bearing_deg':-35.,'distance_m':2.}]}
        with patch('backend.agent.intent.requests.post',side_effect=[
            tool('follow_corridor',{'ordinal':1,'side':'right'}),
            Mock(json=Mock(return_value={'message':{'content':json.dumps({'name':'cross_door','arguments':{'side':'right','reference_text':'direita'}})}}))]) as post:
            result=parse_robot_intent('atravesse a porta da direita',context=context,binary_router=False)
        self.assertEqual(result.action.action_type,'cross_door')
        self.assertEqual(result.action.target_id,'right')
        self.assertEqual(post.call_count,2)

    def test_count_is_a_typed_sensor_query_not_generic_vlm_prose(self):
        with patch('backend.agent.intent.requests.post',return_value=tool('query_visible_doors',{})):
            result=parse_robot_intent('quantas você ver?',binary_router=False)
        self.assertEqual(result.action.action_type,'query_visible_doors')

    def test_two_second_detector_interval_keeps_depth_supported_contours(self):
        door={'x':0.,'y':0.,'frame_outline_3d':[[-.4,.5,2.],[-.4,-.5,2.],[.4,-.5,2.],[.4,.5,2.]]}
        k=np.array([[80.,0,50],[0,80,50],[0,0,1]])
        packet=(np.zeros((100,100,3),np.uint8),np.full((100,100),2.,np.float32),k,np.eye(4),2.,9.95)
        frame={'received_at':8.,'doors':[door]}
        self.assertEqual(len(project_measured_doors([frame],packet,10.)),1)
        packet[1][:]=1. # Current foreground occludes both old jambs.
        self.assertEqual(project_measured_doors([frame],packet,10.),[])

    def test_ui_and_dialogue_share_two_jambs_without_promoting_uncertain_opening(self):
        now=time.monotonic()
        open_door={'id':'portal-1','x':2.,'y':-1.,'frame_id':'map','width_m':1.2,'bbox':[.6,.1,.9,.9]}
        uncertain={'id':'jamb-left','x':2.,'y':1.,'frame_id':'map','bbox':[.1,.1,.4,.9],
            'source':'opencv_rgbd_edges','frame_geometry_status':'jamb_depth_measured'}
        frame={'received_at':now,'capture_pose':[0.,0.,0.],'doors':[open_door],'door_candidates':[uncertain]}
        mapping=SimpleNamespace(lock=threading.RLock(),memory=SimpleNamespace(lock=threading.RLock(),latest_pose=[0.,0.,0.]),detection_preview=frame)
        snapshot={'sensor_age_s':.1,'frame_id':'map','semantic_memory':{'last_visit_pose':[0.,0.,0.]}}
        observations=current_door_observations(mapping,snapshot)
        self.assertEqual(len(observations),sum(len(door_camera_view(mapping,now)[k]) for k in ('doors','door_candidates')))
        self.assertEqual(len(observations),2)
        left=next(d for d in observations if d['id']=='jamb-left')
        self.assertFalse(left['traversable']);self.assertEqual(left['state'],'opening_uncertain')
        self.assertEqual(left['distance_m'],2.24)
        frame['received_at']-=5.
        self.assertEqual(current_door_observations(mapping,snapshot),[])

    def test_display_jamb_id_survives_detector_jitter_and_upgrades_to_metric_id(self):
        candidate={'x':2.,'y':1.}
        bind_door_ids([], [candidate], [], [], 'map')
        first_id=candidate['id']
        second={'x':2.05,'y':1.02}
        bind_door_ids([], [second], [{'door_candidates':[candidate]}], [], 'map')
        self.assertEqual(second['id'],first_id)
        portal={'id':'portal-1','x':2.,'y':1.,'frame_id':'map','yaw':0.,'width_m':1.2}
        second.update(yaw=0.,width_m=1.2)
        bind_door_ids([second],[],[],[portal],'map')
        self.assertEqual(second['id'],'portal-1')

    def test_portal_display_binding_uses_the_measured_plane_and_rejects_ambiguity(self):
        first={'id':'portal-1','x':2.,'y':1.,'frame_id':'map','yaw':0.,'width_m':1.2}
        corner={**first,'id':'portal-2','yaw':np.pi/2}
        jamb={'x':2.,'y':1.,'yaw':np.pi/2,'width_m':1.2}
        bind_door_ids([jamb],[],[],[first,corner],'map')
        self.assertEqual(jamb['id'],'portal-2')
        uncertain={'x':2.,'y':1.,'yaw':0.,'width_m':1.2,'id':'portal-1'}
        other={**first,'id':'portal-3','y':1.15}
        bind_door_ids([uncertain],[],[{'doors':[first]}],[first,other],'map')
        self.assertTrue(uncertain['id'].startswith('jamb-'))

    def test_camera_keeps_both_perpendicular_portals_and_reports_verified_geometry(self):
        now=time.monotonic()
        first={'id':'portal-1','x':2.,'y':1.,'frame_id':'map','yaw':0.,'width_m':1.2,
               'tracking_status':'confirmed'}
        second={**first,'id':'portal-2','yaw':np.pi/2}
        previews={'received_at':now,'capture_pose':[0.,0.,0.],'doors':[first,second]}
        mapping=SimpleNamespace(lock=threading.RLock(),detection_preview=previews,
                                memory=SimpleNamespace(lock=threading.RLock(),latest_pose=[0.,0.,0.]))
        snapshot={'sensor_age_s':.1,'frame_id':'map',
                  'semantic_memory':{'last_visit_pose':[0.,0.,0.],'portals':[first,second]}}
        observed=current_door_observations(mapping,snapshot)
        self.assertEqual({d['id'] for d in observed if d['portal_geometry_verified']},{'portal-1','portal-2'})
        self.assertTrue(all(not d['traversable'] for d in observed))

    def test_reassociation_prefers_confirmed_portal_over_partial_candidate_with_same_outer_jambs(self):
        first = {'id': 'portal-1', 'x': 3., 'y': 0., 'frame_id': 'map', 'yaw': 0.,
                 'width_m': 1.8, 'tracking_status': 'confirmed',
                 'frame_outline_3d': [[3., -1., 0.], [3., -1., 2.], [3., 1., 2.], [3., 1., 0.]]}
        partial = {**first, 'id': 'portal-2', 'y': -.15, 'width_m': 1.5, 'tracking_status': 'candidate',
                   'frame_outline_3d': first['frame_outline_3d'][::-1]}
        now = time.monotonic()
        for candidate, expected in (
            (partial, {'portal-1'}),
            ({**partial, 'tracking_status': 'confirmed'}, set()),
            ({**partial, 'frame_outline_3d': [[3.2, -.7, 0.], [3.2, -.7, 2.], [3.2, 1., 2.], [3.2, 1., 0.]]}, set()),
        ):
            with self.subTest(candidate=candidate):
                portals = [first, candidate]
                current = {**first, 'width_m': 1.7}
                bind_door_ids([current], [], [], portals, 'map')
                preview = {'received_at': now, 'capture_pose': [0., 0., 0.], 'doors': [current]}
                mapping = SimpleNamespace(lock=threading.RLock(), detection_preview=preview,
                    memory=SimpleNamespace(lock=threading.RLock(), latest_pose=[0., 0., 0.]))
                snapshot = {'sensor_age_s': .1, 'frame_id': 'map',
                            'semantic_memory': {'last_visit_pose': [0., 0., 0.], 'portals': portals}}

                views = current_door_observations(mapping, snapshot)

                self.assertEqual({d['id'] for d in views if d['portal_geometry_verified']}, expected)
                self.assertTrue(all(d['state'] == 'opening_uncertain' and not d['traversable'] for d in views))

    def test_partial_inner_span_does_not_spawn_another_portal_with_the_same_outer_jambs(self):
        memory = VisitMemory()
        full = {'x': 3., 'y': 0., 'yaw': 0., 'kind': 'visual_rgbd_door', 'source': 'opencv_rgbd_edges',
                'width_m': 1.8, 'frame_outline_3d': [[3., -1., 0.], [3., -1., 2.], [3., 1., 2.], [3., 1., 0.]]}
        pose = {'x': 0., 'y': 0., 'yaw': 0., 'frame_id': 'map'}
        memory.register_doors([full], {**pose, 'stamp_s': 1.}, 'first')
        memory.register_doors([full], {**pose, 'stamp_s': 2.}, 'second')

        memory.register_doors([{**full, 'y': -.18, 'width_m': 1.44}], {**pose, 'stamp_s': 3.}, 'occluded')

        self.assertEqual([(p['id'], p['width_m'], p['evidence_ids']) for p in memory.portals],
                         [('portal-1', 1.8, ['first', 'second'])])

    def test_exact_current_frame_wins_over_an_old_partial_portal(self):
        frame = {'id': 'portal-1', 'x': 3., 'y': 0., 'yaw': 0., 'width_m': 1.805, 'frame_id': 'map',
                 'tracking_status': 'confirmed',
                 'frame_outline_3d': [[2.92, 1.1, 0.], [2.92, 1.1, 2.4], [2.92, -1.1, 2.4], [2.92, -1.1, 0.]]}
        partial = {**frame, 'id': 'portal-2', 'y': -.25, 'width_m': 1.318,
                   'frame_outline_3d': [[2.85, .91, 0.], [2.85, .91, 2.4], *frame['frame_outline_3d'][2:]]}
        now = time.monotonic()
        for width, verified_ids in ((1.608, {'portal-1'}), (1.501, set())):
            with self.subTest(width=width):
                observation = {**frame, 'width_m': width, 'y': -.15}
                bind_door_ids([observation], [], [], [frame, partial], 'map')
                preview = {'received_at': now, 'capture_pose': [0., 0., 0.], 'doors': [observation]}
                mapping = SimpleNamespace(lock=threading.RLock(), detection_preview=preview,
                    memory=SimpleNamespace(lock=threading.RLock(), latest_pose=[0., 0., 0.]))
                snapshot = {'sensor_age_s': .1, 'frame_id': 'map',
                            'semantic_memory': {'last_visit_pose': [0., 0., 0.], 'portals': [frame, partial]}}
                views = current_door_observations(mapping, snapshot)
                self.assertEqual({d['id'] for d in views if d['portal_geometry_verified']}, verified_ids)
                self.assertTrue(all(d['state'] == 'opening_uncertain' and not d['traversable'] for d in views))

    def test_live_depth_preserves_outer_frame_during_partial_aperture(self):
        frame = {'id': 'portal-1', 'x': 2., 'y': 0., 'yaw': 0., 'width_m': 1.25, 'frame_id': 'map',
                 'tracking_status': 'confirmed',
                 'frame_outline_3d': [[2., -.7, -1.], [2., -.7, 1.], [2., .7, 1.], [2., .7, -1.]]}
        partial = {'source': 'opencv_rgbd_edges', 'width_m': .9,
                   'frame_outline_3d': [[2., -.33, -1.], [2., -.33, 1.], *frame['frame_outline_3d'][2:]]}
        behind = {'source': 'opencv_rgbd_edges', 'width_m': .9, 'frame_outline_3d': [
            [2.4, y, z] for _, y, z in partial['frame_outline_3d']]}
        neighbor = {'source': 'opencv_rgbd_edges', 'width_m': .9, 'frame_outline_3d': [
            [x, y + 1.45, z] for x, y, z in partial['frame_outline_3d']]}
        rgb = np.zeros((100, 100, 3), dtype=np.uint8)
        depth = np.full((100, 100), 2., dtype=np.float32)
        k = np.array([[60., 0., 50.], [0., 60., 50.], [0., 0., 1.]])
        transform = np.array([[0., 0., 1., 0.], [1., 0., 0., 0.], [0., -1., 0., 0.], [0., 0., 0., 1.]])
        packet = (rgb, depth, k, transform, 2., time.monotonic())

        measured, uncertain = separate_partial_apertures([partial, behind, neighbor], [frame], packet, 'map')

        self.assertEqual(measured, [behind, neighbor])
        self.assertEqual([item['id'] for item in uncertain], ['portal-1'])
        self.assertEqual(uncertain[0]['state'], 'opening_uncertain')
        self.assertEqual(uncertain[0]['frame_outline_3d'], frame['frame_outline_3d'])
        self.assertNotIn('width_m', uncertain[0])

        narrowed = {**partial, 'frame_outline_3d': frame['frame_outline_3d']}
        self.assertEqual(separate_partial_apertures([narrowed], [frame], packet, 'map'), ([], uncertain))

        depth[:, :48] = np.nan  # Occlude the original outer jamb in this frame.
        self.assertEqual(separate_partial_apertures([partial], [frame], packet, 'map'), ([partial], []))

    def test_depth_measured_frame_keeps_its_portal_id_without_a_measured_aperture(self):
        frame = {'id': 'portal-1', 'x': 3., 'y': 0., 'yaw': 0., 'width_m': 1.8, 'frame_id': 'map',
                 'tracking_status': 'confirmed',
                 'frame_outline_3d': [[3., 1., 0.], [3., 1., 2.], [3., -1., 2.], [3., -1., 0.]]}
        candidate = {k: frame[k] for k in ('x', 'y', 'yaw', 'frame_outline_3d')}
        candidate.update(component='door_frame', frame_geometry_status='jamb_depth_measured')
        bind_door_ids([], [candidate], [], [frame], 'map')
        now = time.monotonic()
        preview = {'received_at': now, 'capture_pose': [0., 0., 0.], 'door_candidates': [candidate]}
        mapping = SimpleNamespace(lock=threading.RLock(), detection_preview=preview,
            memory=SimpleNamespace(lock=threading.RLock(), latest_pose=[0., 0., 0.]))
        snapshot = {'sensor_age_s': .1, 'frame_id': 'map',
                    'semantic_memory': {'last_visit_pose': [0., 0., 0.], 'portals': [frame]}}

        observation, = current_door_observations(mapping, snapshot)

        self.assertEqual(observation['id'], 'portal-1')
        self.assertIsNone(observation['width_m'])
        self.assertFalse(observation['portal_geometry_verified'])
        self.assertFalse(observation['traversable'])

    def test_closed_leaf_preview_keeps_assistance_id_without_inventing_glass_range(self):
        now=time.monotonic()
        frame={'received_at':now,'capture_pose':[0.,0.,0.],'doors':[],
            'door_candidates':[{'id':'closed-1','bbox':[.2,.1,.5,.9],'component':'door_leaf','state':'closed_hypothesis'}]}
        mapping=SimpleNamespace(lock=threading.RLock(),memory=SimpleNamespace(lock=threading.RLock(),latest_pose=[0.,0.,0.]),detection_preview=frame)
        snapshot={'sensor_age_s':.1,'frame_id':'map','semantic_memory':{'last_visit_pose':[0.,0.,0.]},
            'closed_doors':[{'id':'closed-1','age_s':1.,'frame_id':'map','capture_pose':{'x':0.,'y':0.,'yaw':0.},
                'position':[2.,1.,1.],'kind':'glass_sliding','state':'closed_hypothesis'}]}
        doors=current_door_observations(mapping,snapshot)
        self.assertEqual(len(doors),1)
        self.assertEqual(doors[0]['id'],'closed-1');self.assertIsNone(doors[0]['distance_m'])
        self.assertFalse(doors[0]['traversable'])

    def test_closed_projection_without_xy_keeps_one_id_across_detector_frames(self):
        k=np.array([[80.,0,50],[0,80,50],[0,0,1.]])
        door={'id':'closed-1','frame_outline_3d':[[-.4,.5,2.],[-.4,-.5,2.],[.4,-.5,2.],[.4,.5,2.]]}
        frames=[{'received_at':9.,'door_candidates':[door]},{'received_at':9.8,'door_candidates':[door]}]
        packet=(np.zeros((100,100,3),np.uint8),np.full((100,100),2.,np.float32),k,np.eye(4),1.,9.95)
        projected=project_measured_doors(frames,packet,10.,field='door_candidates')
        self.assertEqual(len(projected),1);self.assertEqual(projected[0]['id'],'closed-1')
