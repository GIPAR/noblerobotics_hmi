"""Testes de decisões de exploração; não usam a planta de referência do mundo."""
import sys
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src/smartwheelchair/scripts'))
try:
    from nara_exploration import choose_viewpoint,clear_segment,ExplorationService
except ImportError:
    choose_viewpoint=None

@unittest.skipIf(choose_viewpoint is None,'Executar no ambiente ROS 2')
class ExplorationTest(unittest.TestCase):
    def test_straight_narrow_corridor_can_be_explored_without_turning_in_place(self):
        from nara_navigation import footprint_is_free
        grid=np.full((60,240),100,dtype=np.int16)
        # 1.6 m passage, known up to x=9 m; unknown beyond. The chair fits
        # facing along it even though it cannot spin around its axle here.
        grid[14:46,2:180]=0
        grid[14:46,180:]=-1
        meta={'origin':[0,-1.5],'resolution':.05}
        goal,clusters=choose_viewpoint(grid,meta,(2.,0.,0.))
        self.assertIsNotNone(goal,'A traversable corridor must not require a 2.3 m turning diameter')
        self.assertGreater(clusters,0)
        self.assertGreater(goal['x'],3.)
        self.assertLess(abs(goal['yaw']),.35)
        self.assertTrue(footprint_is_free(grid,meta['origin'],.05,goal['x'],goal['y'],goal['yaw']))

    def test_corridor_narrower_than_body_is_not_made_traversable(self):
        grid=np.full((60,240),100,dtype=np.int16)
        grid[24:36,2:180]=0;grid[24:36,180:]=-1  # 60 cm, chair wider
        goal,_=choose_viewpoint(grid,{'origin':[0,-1.5],'resolution':.05},(2.,0.,0.))
        self.assertIsNone(goal)

    def test_repeated_failed_goals_wait_and_retry_until_explicit_stop(self):
        clock=[100.]
        node=SimpleNamespace(lock=threading.RLock(),motion_epoch=1,stop_requested=False,
            safety_bridge_time=100.,safety_bridge_status='ready',scan_times={'front':100.,'rear':100.},
            navigation=SimpleNamespace(lock=threading.RLock(),active=False,grid=np.zeros((10,10)),
                meta={'origin':[0,0],'resolution':1.},snapshot=lambda:{'active':False,'status':'failed'},cancel=Mock()),
            mapping=SimpleNamespace(observe=lambda model:{'accepted':False},memory=SimpleNamespace(
                investigating=False,track_pose=Mock(),investigation_mask=lambda *args:(None,None))),
            get_clock=lambda:SimpleNamespace(now=lambda:SimpleNamespace(nanoseconds=int(clock[0]*1e9))),
            stop_robot=Mock(),publish_twist=Mock())
        class StopAfterAudit:
            def wait(self,seconds):
                clock[0]+=seconds;node.safety_bridge_time=clock[0]
                node.scan_times={'front':clock[0],'rear':clock[0]}
                return clock[0]>=155.
            def is_set(self):return clock[0]>=155.
        service=ExplorationService(node,lambda:'model');service._pose=lambda:(0,0,0)
        service.recovery=SimpleNamespace(run=lambda *args:False,last={})
        goal={'x':2.,'y':0.,'yaw':0.,'kind':'survey','path_estimate_m':2.}
        service.graph=SimpleNamespace(invoke=lambda state:{'goal':goal,'accepted':True,'reason':'accepted'})
        service.update(active=True)
        with patch('nara_exploration.time.monotonic',side_effect=lambda:clock[0]):
            service._run(1,StopAfterAudit())
        self.assertGreaterEqual(clock[0],155.,'Mission must not terminate after four failed goals')
        self.assertGreater(service.state['goals_sent'],8)
        self.assertFalse(service.active);node.stop_robot.assert_called_once()

    def test_frontier_goal_is_known_free_and_failed_goal_is_avoided(self):
        from nara_navigation import footprint_is_free
        grid=np.full((160,180),-1,dtype=np.int16);grid[10:150,10:120]=0
        grid[10:150,10]=100
        meta={'origin':[-4,-4],'resolution':.05}
        goal,clusters=choose_viewpoint(grid,meta,(0,0,0))
        self.assertIsNotNone(goal);self.assertGreater(clusters,0)
        self.assertTrue(footprint_is_free(grid,meta['origin'],.05,goal['x'],goal['y'],goal['yaw']))
        other,_=choose_viewpoint(grid,meta,(0,0,0),failed=[(goal['x'],goal['y'])])
        if other:self.assertGreaterEqual(np.hypot(other['x']-goal['x'],other['y']-goal['y']),.9)

    def test_isolated_free_island_is_not_a_goal(self):
        grid=np.full((160,180),100,dtype=np.int16)
        grid[15:60,15:60]=0;grid[80:150,90:160]=0;grid[100:130,160:]= -1
        meta={'origin':[0,0],'resolution':.05}
        goal,_=choose_viewpoint(grid,meta,(1.6,1.6,0))
        if goal:self.assertLess(goal['x'],3);self.assertLess(goal['y'],3)

    def test_survey_goal_has_turning_space_and_arrival_heading(self):
        grid=np.zeros((160,180),dtype=np.int16);grid[[0,-1],:]=100;grid[:,[0,-1]]=100
        meta={'origin':[-4,-4],'resolution':.05}
        goal,_=choose_viewpoint(grid,meta,(0,0,0))
        self.assertIsNotNone(goal)
        from nara_navigation import footprint_is_free
        # Cabe em todas as orientações: não escolher junto à parede e exigir giro.
        for yaw in np.linspace(-np.pi,np.pi,24):
            self.assertTrue(footprint_is_free(grid,meta['origin'],.05,goal['x'],goal['y'],float(yaw)))

    def test_sensor_shadow_under_robot_does_not_block_bootstrap_or_erase_obstacles(self):
        grid=np.full((200,240),-1,dtype=np.int16)
        grid[60:140,100:220]=0
        meta={'origin':[-4,-5],'resolution':.05};before=grid.copy()
        goal,_=choose_viewpoint(grid,meta,(0,0,0))
        self.assertIsNotNone(goal)
        self.assertTrue(np.array_equal(before,grid))
        grid[100,80]=100  # Obstáculo medido: footprint clearing nunca o remove.
        self.assertIsNone(choose_viewpoint(grid,meta,(0,0,0))[0])

    def test_walls_and_unknown_block_room_association(self):
        grid=np.zeros((80,80),dtype=np.int16);grid[:,40]=100
        self.assertFalse(clear_segment(grid,(0,0),.1,(2,2),(6,2)))
        grid[:,40]=-1
        self.assertFalse(clear_segment(grid,(0,0),.1,(2,2),(6,2)))
        self.assertTrue(clear_segment(grid,(0,0),.1,(1,2),(2,2)))

    def test_stop_invalidates_delayed_start_and_missing_sensor_refuses_start(self):
        node=SimpleNamespace(lock=threading.RLock(),motion_epoch=3,scan_times={'front':time.monotonic(),'rear':0},
                             navigation=SimpleNamespace(active=False),resume_robot=Mock())
        service=ExplorationService(node,lambda:'qwen3.5:2b')
        ok,reason=service.start(expected_epoch=2);self.assertFalse(ok);self.assertIn('invalidou',reason)
        ok,reason=service.start(expected_epoch=3);self.assertFalse(ok);self.assertIn('sensores',reason)
        node.resume_robot.assert_not_called()

    def test_start_is_idempotent_and_does_not_spawn_multiple_loops(self):
        node=SimpleNamespace(lock=threading.RLock(),motion_epoch=3,scan_times={'front':time.monotonic(),'rear':time.monotonic()},
            navigation=SimpleNamespace(active=False,snapshot=lambda:{'server_ready':True,'grid':{},'map_to_odom':{}}),
            resume_robot=lambda:True,stop_robot=Mock())
        service=ExplorationService(node,lambda:'qwen3.5:2b')
        service._run=lambda epoch,event:event.wait(1)
        self.assertTrue(service.start()[0]);first=service.thread
        self.assertTrue(service.start()[0]);self.assertIs(service.thread,first)
        service.stop();first.join(timeout=1);self.assertFalse(service.active);node.stop_robot.assert_called_once()

    def test_recovery_never_bypasses_unknown_space_or_sensor_guard(self):
        node=SimpleNamespace(lock=threading.RLock(),motion_epoch=3,stop_requested=False,
            navigation=SimpleNamespace(active=False,lock=threading.RLock(),grid=np.full((100,100),-1),
                meta={'origin':[-5,-5],'resolution':.1}),publish_twist=Mock(return_value=False))
        service=ExplorationService(node,lambda:'model');service._pose=lambda:(0,0,0)
        self.assertFalse(service._backoff(3,threading.Event()))
        node.publish_twist.assert_called_once_with(0,0)
        node.navigation.grid=np.zeros((100,100));node.publish_twist.reset_mock()
        self.assertFalse(service._backoff(3,threading.Event()))
        self.assertEqual(node.publish_twist.call_args_list[0].args,(-.1,0))
        self.assertEqual(node.publish_twist.call_args_list[-1].args,(0,0))
        self.assertEqual(service.snapshot()['recoveries'],0)

    def test_start_rejects_active_estop_and_never_calls_resume_robot(self):
        now=time.monotonic()
        node=SimpleNamespace(
            lock=threading.RLock(),motion_epoch=5,stop_requested=True,
            scan_times={'front':now,'rear':now},
            safety_bridge_time=now,safety_bridge_status='estop',
            bridge_ack_enabled=False,bridge_ack_epoch=5,bridge_ack_time=now,
            navigation=SimpleNamespace(active=False,snapshot=lambda:{'server_ready':True,'grid':{},'map_to_odom':{}}),
            resume_robot=Mock(return_value=True),stop_robot=Mock())
        service=ExplorationService(node,lambda:'qwen3.5:2b')
        service._run=lambda epoch,event:event.wait(1)
        ok,reason=service.start(expected_epoch=5)
        self.assertFalse(ok)
        self.assertIn('Parada ativa',reason)
        node.resume_robot.assert_not_called()
        self.assertFalse(service.active)
        self.assertIsNone(service.thread)

    def test_start_never_calls_resume_robot_when_control_already_released(self):
        now=time.monotonic()
        node=SimpleNamespace(
            lock=threading.RLock(),motion_epoch=6,stop_requested=False,
            scan_times={'front':now,'rear':now},
            safety_bridge_time=now,safety_bridge_status='ready',
            bridge_ack_enabled=True,bridge_ack_epoch=6,bridge_ack_time=now,
            navigation=SimpleNamespace(active=False,snapshot=lambda:{'server_ready':True,'grid':{},'map_to_odom':{}}),
            resume_robot=Mock(return_value=True),stop_robot=Mock())
        service=ExplorationService(node,lambda:'qwen3.5:2b')
        service._run=lambda epoch,event:event.wait(1)
        ok,_=service.start(expected_epoch=6)
        self.assertTrue(ok)
        node.resume_robot.assert_not_called()
        service.stop();service.thread.join(timeout=1)

    def test_start_requires_fresh_bridge_ack_and_rejects_active_manual_pull(self):
        now=time.monotonic()
        def make_node(**overrides):
            base=dict(
                lock=threading.RLock(),motion_epoch=7,stop_requested=False,
                scan_times={'front':now,'rear':now},
                safety_bridge_time=now,safety_bridge_status='ready',
                bridge_ack_enabled=True,bridge_ack_epoch=7,bridge_ack_time=now,
                manual_pull_session=SimpleNamespace(active=False),
                navigation=SimpleNamespace(active=False,snapshot=lambda:{'server_ready':True,'grid':{},'map_to_odom':{}}),
                resume_robot=Mock(return_value=True),stop_robot=Mock())
            base.update(overrides)
            return SimpleNamespace(**base)

        for label,overrides in (
            ('stale_bridge',{'safety_bridge_time':now-2.0}),
            ('bridge_estop',{'safety_bridge_status':'estop'}),
            ('ack_disabled',{'bridge_ack_enabled':False}),
            ('ack_wrong_epoch',{'bridge_ack_epoch':6}),
            ('ack_stale',{'bridge_ack_time':now-2.0}),
            ('active_pull',{'manual_pull_session':SimpleNamespace(active=True)}),
            ('map_backup',{'map_backup_in_progress':True}),
            ('empty_scans',{'scan_times':{}}),
        ):
            with self.subTest(case=label):
                node=make_node(**overrides)
                service=ExplorationService(node,lambda:'qwen3.5:2b')
                ok,_=service.start(expected_epoch=7)
                self.assertFalse(ok)
                node.resume_robot.assert_not_called()

    def test_pose_rejects_stale_or_future_tf_and_accepts_fresh_tf(self):
        from geometry_msgs.msg import TransformStamped
        now_ns=20_000_000_000

        def make_tf(stamp_ns):
            tf=TransformStamped()
            tf.header.stamp.sec=stamp_ns//1_000_000_000
            tf.header.stamp.nanosec=stamp_ns%1_000_000_000
            tf.transform.translation.x=1.5
            tf.transform.translation.y=-0.5
            tf.transform.rotation.w=1.0
            return tf

        for bad_ns in (0, now_ns-2_000_000_000, now_ns+500_000_000):
            with self.subTest(stamp_ns=bad_ns):
                node=SimpleNamespace(
                    robot_codename='alfa',
                    navigation=SimpleNamespace(frame='map'),
                    mapping=SimpleNamespace(tf=SimpleNamespace(lookup_transform=lambda *_:make_tf(bad_ns))),
                    get_clock=lambda:SimpleNamespace(now=lambda:SimpleNamespace(nanoseconds=now_ns)))
                service=ExplorationService.__new__(ExplorationService)
                service.node=node
                with self.assertRaises(RuntimeError):
                    service._pose()

        node=SimpleNamespace(
            robot_codename='alfa',
            navigation=SimpleNamespace(frame='map'),
            mapping=SimpleNamespace(tf=SimpleNamespace(lookup_transform=lambda *_:make_tf(now_ns-100_000_000))),
            get_clock=lambda:SimpleNamespace(now=lambda:SimpleNamespace(nanoseconds=now_ns)))
        service=ExplorationService.__new__(ExplorationService)
        service.node=node
        x,y,yaw=service._pose()
        self.assertAlmostEqual(x,1.5);self.assertAlmostEqual(y,-0.5);self.assertAlmostEqual(yaw,0.0)

    def test_backoff_propagates_expected_epoch(self):
        node=SimpleNamespace(lock=threading.RLock(),motion_epoch=9,stop_requested=False,
            navigation=SimpleNamespace(active=False,lock=threading.RLock(),grid=np.zeros((100,100)),
                meta={'origin':[-5,-5],'resolution':.1}),publish_twist=Mock(return_value=False))
        service=ExplorationService(node,lambda:'model');service._pose=lambda:(0,0,0)
        service._backoff(9,threading.Event())
        self.assertEqual(node.publish_twist.call_args_list[0].kwargs.get('expected_epoch'),9)
