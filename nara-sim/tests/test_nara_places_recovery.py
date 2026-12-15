import json
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock,patch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src/smartwheelchair/scripts'))
from nara_map_store import MapStore


def test_editing_source_world_does_not_change_pinned_runtime_map(tmp_path):
    source=tmp_path/'source.world';source.write_text('world-v1')
    root=tmp_path/'maps';root.mkdir();runtime=root/'runtime-world.sdf';runtime.write_text('world-v1')
    store=MapStore(root,'map',source);identifier=store.manifest['map_id']
    source.write_text('world-v2-not-loaded')
    restored=MapStore(root,'map',source)
    assert restored.manifest['map_id']==identifier
    assert restored.world_hash==store.world_hash
    assert (store.session_dir/'manifest.json').exists()
    # Only the next actual simulated world changes the pinned file.
    runtime.write_text('world-v2-loaded')
    changed=MapStore(root,'map',source)
    assert changed.manifest['map_id']!=identifier
    assert (store.session_dir/'manifest.json').exists()
from nara_semantic_memory import SemanticMemory,measured_passage
from nara_recovery import scan_grid,feasible_candidates,RecoveryService
from nara_rgbd_mapping import MappingService

class PlaceRecoveryTest(unittest.TestCase):
    def capture(self,x=0):return {'x':x,'y':0.,'yaw':0.,'frame_id':'map'}
    def add(self,m,x=0,room='galeria',region=None):
        return m.add(self.capture(x),{'room_type':room,'description':'Painel e pedestal','visible_labels':['painel']},
                     [],'YWJj','model',10,lambda a,b:True,region)

    def test_late_frame_keeps_capture_region_after_portal_transition(self):
        m=SemanticMemory();before=m.reserve(self.capture(),lambda a,b:True)
        m.pending_portal='portal-1';m.transition_from=before
        after=m.reserve(self.capture(1),lambda a,b:True)
        frame=self.add(m,0,region=before)
        self.assertEqual(frame['region_id'],before);self.assertNotEqual(before,after)
        self.assertEqual(m.snapshot()['edges'][0]['target'],after)

    def test_seeing_door_alone_does_not_create_portal(self):
        m=SemanticMemory();self.add(m)
        self.assertEqual(m.snapshot()['portals'],[])

    def test_passage_requires_measured_walls_and_crossing(self):
        grid=np.zeros((160,160),dtype=np.int16);meta={'origin':[-4,-4],'resolution':.05,'frame_id':'map'}
        grid[58:61,:]=100;grid[100:103,:]=100
        self.assertIsNotNone(measured_passage(grid,meta,(0,0,0)))
        m=SemanticMemory();m.track_pose((0,0,0),grid,meta)
        self.assertEqual(m.portals,[])  # a geometric bottleneck is not a door
        m.register_doors([{'x':.5,'y':0,'yaw':0,'width_m':2.1,'kind':'visual_rgbd_door','state':'open'}],self.capture(),'view-1')
        self.assertEqual(m.portals[0]['observed_crossings'],0)
        m.track_pose((1.,0,0),grid,meta)
        self.assertEqual(m.portals[0]['observed_crossings'],1)
        m.track_pose((1.1,0,0),grid,meta)
        self.assertEqual(m.portals[0]['observed_crossings'],1)
        grid[:]=-1
        self.assertIsNone(measured_passage(grid,meta,(0,0,0)))

    def test_summary_rejects_fabricated_evidence_and_class_changes(self):
        m=SemanticMemory()
        for x in (0,.7,1.4):self.add(m,x)
        request=m.summary_input('region-1')
        summary={'room_type':'galeria','name':'Galeria de exposição','description':'Painéis observados',
                 'evidence_ids':['view-1','invented']}
        self.assertFalse(m.apply_summary(request,summary,'model'))
        summary['evidence_ids']=['view-1','view-2'];summary['room_type']='laboratorio'
        self.assertFalse(m.apply_summary(request,summary,'model'))
        summary['room_type']='galeria';self.assertTrue(m.apply_summary(request,summary,'model'))

    def test_unknown_views_never_become_named_room(self):
        m=SemanticMemory()
        for x in (0,.7,1.4):self.add(m,x,room='desconhecido')
        self.assertEqual(m.regions[0]['name'],'Local em investigação')
        request=m.summary_input('region-1')
        self.assertIsNotNone(request)
        self.assertTrue(m.apply_summary(request,{'room_type':'desconhecido','name':'nome inventado',
                        'description':'Evidências ainda ambíguas','evidence_ids':['view-1','view-2'],
                        'evidence_sufficient':False},'model'))
        self.assertEqual(m.regions[0]['name'],'Local em investigação')

    def test_long_connected_corridor_keeps_capture_context(self):
        m=SemanticMemory()
        for x in range(10):self.add(m,float(x))
        self.assertEqual(len(m.regions),1)
        self.assertEqual(m.regions[0]['independent_views'],10)

    def test_combined_unknown_views_allow_explicit_llm_hypothesis(self):
        m=SemanticMemory()
        for x in (0,.7,1.4):self.add(m,x,room='desconhecido')
        request=m.summary_input('region-1')
        self.assertTrue(m.apply_summary(request,{'room_type':'galeria','name':'Galeria de painéis',
                      'description':'Painéis vistos em diferentes ângulos','evidence_ids':['view-1','view-3'],
                      'evidence_sufficient':True},'model'))
        self.assertEqual(m.regions[0]['status'],'llm_multi_view_hypothesis')

    def test_restore_same_map_and_archive_changed_world(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);world=root/'world.sdf';world.write_text('world-v1')
            store=MapStore(root/'maps','map',world);identifier=store.manifest['map_id']
            store.save({'frame_id':'map','objects':[{'id':'object-1'}],'points':[]})
            m=SemanticMemory(store.session_dir/'observations.json',identifier)
            for x in (0,.7,1.4):self.add(m,x)
            restored=MapStore(root/'maps','map',world)
            self.assertEqual(restored.manifest['map_id'],identifier);self.assertEqual(len(restored.load()['objects']),1)
            loaded=SemanticMemory(restored.session_dir/'observations.json',identifier,autoload=True)
            self.assertEqual(loaded.snapshot()['keyframe_count'],3);self.assertEqual(loaded.image('view-1'),'YWJj')
            self.assertIsNone(loaded.active_region)
            wrong=SemanticMemory(restored.session_dir/'observations.json','different',autoload=True)
            self.assertTrue(wrong.load_error);self.assertEqual(wrong.regions,[])
            world.write_text('world-v2');other=MapStore(root/'maps','map',world)
            self.assertNotEqual(other.manifest['map_id'],identifier);self.assertIsNone(other.load())
            self.assertTrue(store.session_dir.exists())

    def test_recovery_requires_known_full_swept_footprint(self):
        unknown=np.full((160,160),-1,dtype=np.int16)
        self.assertEqual(feasible_candidates(unknown,[-4,-4],.05),[])
        free=np.zeros_like(unknown)
        ids={c['id'] for c in feasible_candidates(free,[-4,-4],.05)}
        self.assertIn('reverse',ids);self.assertIn('turn_left',ids)
        # Front overhang sweeps into this obstacle during the left rotation.
        point=[[.95,.60]]
        blocked={c['id'] for c in feasible_candidates(free,[-4,-4],.05,point)}
        self.assertNotIn('turn_left',blocked)

    def test_ray_tracing_does_not_clear_past_obstacle(self):
        grid,origin,res=scan_grid([{'origin':[0,0],'ends':[[2,0]],'hits':[True]}])
        x,y=np.floor((np.array([2.1,0])-origin)/res).astype(int)
        self.assertEqual(grid[y,x],-1)
        x,y=np.floor((np.array([2.,0])-origin)/res).astype(int)
        self.assertEqual(grid[y,x],100)

    def test_slow_egress_can_leave_margin_but_never_approach_or_turn(self):
        from nara_safety import swept_collision
        points=[[-.31,0.]]
        self.assertFalse(swept_collision(points,.08,0))
        self.assertTrue(swept_collision(points,-.08,0))
        self.assertTrue(swept_collision(points,0,.1))
        self.assertTrue(swept_collision([[-.22,0.]],.08,0))
        self.assertTrue(swept_collision(points,.25,0))
        self.assertTrue(swept_collision(points+[[1.1,0.]],.08,0))

    def test_recovery_refuses_stale_sensor_without_llm_or_movement(self):
        node=SimpleNamespace(lock=threading.RLock(),scan_times={'front':0,'rear':0},safety_rays={})
        recovery=RecoveryService(node,lambda:'model')
        self.assertEqual(recovery.candidates(),[])

    def recovery_with_depth(self,depth):
        angles=np.linspace(-np.pi,np.pi,720)
        rays={'origin':[0,0],'ends':np.column_stack((3*np.cos(angles),3*np.sin(angles))).tolist(),'hits':[False]*720}
        transform=SimpleNamespace(transform=SimpleNamespace(rotation=SimpleNamespace(x=0,y=0,z=0,w=1),translation=SimpleNamespace(x=0,y=0,z=0)))
        tf=Mock();tf.lookup_transform.return_value=transform
        optical=np.array([[0,0,1,.6],[-1,0,0,0],[0,-1,0,.8],[0,0,0,1.]])
        k=np.array([[60,0,20],[0,60,20],[0,0,1.]])
        mapping=SimpleNamespace(lock=threading.RLock(),packet=(None,depth,k,optical,1.,time.monotonic()),tf=tf,fixed_frame='map')
        node=SimpleNamespace(robot_codename='alfa',lock=threading.RLock(),mapping=mapping,
            scan_times={'front':time.monotonic(),'rear':time.monotonic()},safety_rays={'front':rays,'rear':rays},
            obstacle_points={'front':[],'rear':[]})
        return RecoveryService(node,lambda:'model')

    def test_rgbd_vetoes_elevated_obstacle_missed_by_lidar(self):
        recovery=self.recovery_with_depth(np.full((40,40),.5))
        self.assertNotIn('forward_egress',{c['id'] for c in recovery.candidates()})

    def test_invalid_depth_cannot_authorize_recovery(self):
        recovery=self.recovery_with_depth(np.full((40,40),np.nan))
        self.assertEqual(recovery.candidates(),[])

    def test_stop_during_visual_wait_discards_all_motion(self):
        future=Mock();future.done.return_value=False
        node=SimpleNamespace(lock=threading.RLock(),motion_epoch=2,stop_requested=True,
            navigation=SimpleNamespace(active=False),publish_twist=Mock(),
            mapping=SimpleNamespace(observe=lambda model:{'accepted':True},lock=threading.RLock(),future=future))
        recovery=RecoveryService(node,lambda:'model');recovery.candidates=lambda:[{'id':'reverse'}]
        self.assertFalse(recovery.run(1,threading.Event()));node.publish_twist.assert_not_called()

    def test_transient_tf_error_clears_on_exact_capture_success(self):
        m=MappingService.__new__(MappingService)
        m.suspended=False;m.geometry_future=None;m.last_registration=0;m.lock=threading.RLock()
        m.status={'detail':'old error'};m.fixed_frame='map';m.map=Mock();m.geometry_worker=Mock()
        from builtin_interfaces.msg import Time
        image=SimpleNamespace(header=SimpleNamespace(frame_id='camera_optical',stamp=Time(sec=1)),encoding='32FC1')
        info=SimpleNamespace(k=[1,0,0,0,1,0,0,0,1],width=2,height=2)
        m.pending=(image,image,info,time.monotonic());m.tf=Mock();m.tf.lookup_transform.side_effect=RuntimeError('future')
        m._fuse_pending();self.assertEqual(m.status['sensor'],'waiting_tf');self.assertIsNotNone(m.pending)
        transform=SimpleNamespace(transform=SimpleNamespace(rotation=SimpleNamespace(x=0,y=0,z=0,w=1),translation=SimpleNamespace(x=0,y=0,z=0)))
        m.tf.lookup_transform.side_effect=None;m.tf.lookup_transform.return_value=transform
        m.bridge=Mock();m.bridge.imgmsg_to_cv2.side_effect=[np.zeros((2,2,3)),np.ones((2,2))]
        m._fuse_pending();self.assertEqual(m.status['sensor'],'ready');self.assertIsNone(m.status['sensor_error'])
        self.assertEqual(m.status['detail'],'RGB-D sincronizado com TF')

    def test_registered_rgbd_updates_while_the_mesh_worker_is_busy(self):
        from concurrent.futures import Future

        mapping = MappingService.__new__(MappingService)
        mapping.suspended = False
        mapping.lock = threading.RLock()
        mapping.status = {}
        mapping.last_registration = 0.
        mapping.map = Mock()
        mapping.geometry_worker = Mock()
        busy_geometry = Future()
        mapping.geometry_future = busy_geometry
        new_packet = (None, np.ones((2, 2)), np.eye(3), np.eye(4), 10., time.monotonic())
        mapping.pending = (Mock(), Mock(), Mock(), new_packet[-1])
        mapping.packet = None
        mapping._register_rgbd = Mock(return_value=(new_packet, 'optical'))

        mapping._fuse_pending()

        self.assertIs(mapping.packet, new_packet)
        self.assertIs(mapping.packet_source[0], new_packet)
        self.assertEqual(mapping.packet_source[1], 'optical')
        self.assertIsNone(mapping.pending)
        self.assertIs(mapping.geometry_future, busy_geometry)
        mapping.geometry_worker.submit.assert_not_called()
        self.assertEqual(mapping.status['sensor'], 'ready')

        busy_geometry.set_result(None)
        mapping.last_registration = time.monotonic() - 1.
        next_packet = (*new_packet[:4], 11., time.monotonic())
        mapping.pending = (Mock(), Mock(), Mock(), next_packet[-1])
        mapping._register_rgbd.return_value = (next_packet, 'optical')

        mapping._fuse_pending()

        self.assertIs(mapping.packet, next_packet)
        mapping.geometry_worker.submit.assert_called_once_with(mapping._fuse_geometry, *next_packet[:5], mapping.map)

    def test_relocalization_requires_match_to_saved_slam_node(self):
        m=MappingService.__new__(MappingService);m.lock=threading.RLock()
        m.slam_reference_ids={1,2,3};m.persistence_status={'localization':'awaiting_slam_relocalization'}
        m._on_slam_info(SimpleNamespace(loop_closure_id=40,proximity_detection_id=0))
        self.assertEqual(m.persistence_status['localization'],'awaiting_slam_relocalization')
        m._on_slam_info(SimpleNamespace(loop_closure_id=2,proximity_detection_id=0))
        self.assertEqual(m.persistence_status['localization'],'slam_match_observed')

    def test_gateway_restart_continuity_requires_same_localized_slam_publisher(self):
        poses={str(i):{'x':float(i),'y':0.,'yaw':0.} for i in range(1,4)}
        proof={'publisher_gid':bytes([1]*24).hex(),'stamp_s':100.,'localized':True,'poses':poses}
        for changed,expected in [({},'slam_session_continued'),({'publisher_gid':'other'},'awaiting_slam_relocalization'),
                                 ({'stamp_s':102.},'awaiting_slam_relocalization'),({'localized':False},'awaiting_slam_relocalization'),
                                 ({'poses':{'1':poses['1']}},'awaiting_slam_relocalization')]:
            m=MappingService.__new__(MappingService);m.lock=threading.RLock();m.fixed_frame='map'
            m.persistence_status={'localization':'awaiting_slam_relocalization'}
            m.slam_saved_continuity={**proof,**changed}
            msg=SimpleNamespace(header=SimpleNamespace(frame_id='map',stamp=SimpleNamespace(sec=101,nanosec=0)),
                poses_id=[1,2,3],poses=[SimpleNamespace(position=SimpleNamespace(x=float(i),y=0.),
                    orientation=SimpleNamespace(x=0.,y=0.,z=0.,w=1.)) for i in range(1,4)])
            m.node=SimpleNamespace(robot_codename='alfa',get_publishers_info_by_topic=lambda _: [SimpleNamespace(endpoint_gid=[1]*24)])
            m._on_pose_graph(msg,{'source_timestamp':123,'publication_sequence_number':4})
            self.assertEqual(m.persistence_status['localization'],expected)

    def test_pose_graph_subscription_requests_ros_publisher_metadata(self):
        from rclpy.subscription import Subscription
        m=MappingService.__new__(MappingService);subscription=SimpleNamespace()
        Subscription.callback.fset(subscription,m._on_pose_graph)
        self.assertEqual(subscription._callback_type,Subscription.CallbackType.WithMessageInfo)

    def test_complete_small_graph_can_continue_but_partial_unknown_or_changed_proof_cannot(self):
        for count in (1,2):
            for change,expected in [({},'slam_session_continued'),({'graph_nodes':3},'awaiting_slam_relocalization'),
                    ({'publisher_gid':'other'},'awaiting_slam_relocalization'),({'localized':False},'awaiting_slam_relocalization'),
                    ({'stamp_s':102.},'awaiting_slam_relocalization')]:
                m=MappingService.__new__(MappingService);m.lock=threading.RLock();m.fixed_frame='map'
                m.persistence_status={'localization':'awaiting_slam_relocalization'}
                poses={str(i):{'x':float(i),'y':0.,'yaw':0.} for i in range(1,count+1)}
                m.slam_saved_continuity={'publisher_gid':bytes([1]*24).hex(),'stamp_s':100.,'localized':True,
                    'graph_nodes':count,'poses':poses,**change}
                msg=SimpleNamespace(header=SimpleNamespace(frame_id='map',stamp=SimpleNamespace(sec=101,nanosec=0)),
                    poses_id=list(range(1,count+1)),poses=[SimpleNamespace(position=SimpleNamespace(x=float(i),y=0.),
                    orientation=SimpleNamespace(x=0.,y=0.,z=0.,w=1.)) for i in range(1,count+1)])
                m.node=SimpleNamespace(robot_codename='alfa',get_publishers_info_by_topic=lambda _: [SimpleNamespace(endpoint_gid=[1]*24)])
                m._on_pose_graph(msg,{'source_timestamp':123})
                self.assertEqual(m.persistence_status['localization'],expected,(count,change))

if __name__=='__main__':unittest.main()
