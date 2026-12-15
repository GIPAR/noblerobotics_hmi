"""Consent and force supervisor independent of ROS/Gazebo or language model."""
import unittest
from core.manual_pull import ManualPull,PullLimits,ArmEnvelopeInterlock


class ManualPullTests(unittest.TestCase):
 def fixture(self):
  now=[10.];scene=dict(map_id='a',frame_id='map',generation=1,epoch=3)
  s=ManualPull(PullLimits(force_n=5.,torque_nm=1.,hand_error_m=.05,
      speed_mps=.04,distance_m=.4,slip_m=.06),clock=lambda:now[0])
  s.begin('alice',scene,.3)
  return s,now,scene
 def grip(self,s,now):
  for _ in range(5):
   s.observe(grip=True,force_n=1.,torque_nm=.1,hand_error_m=.01);now[0]+=.1
 def test_no_motion_before_stable_grip_and_separate_owner_consent(self):
  s,now,scene=self.fixture()
  args=dict(travel_m=0.,opening_m=0.,clearance_ok=True,direction_ok=True)
  self.assertEqual(s.tick(scene,**args),0.)
  with self.assertRaises(ValueError):s.confirm_grip('alice',scene)
  self.grip(s,now);token=s.confirm_grip('alice',scene)
  self.assertEqual(s.tick(scene,**args),0.)
  for owner,t,confirmed in [('bob',token,True),('alice','invented',True),('alice',token,False)]:
   with self.assertRaises(ValueError):s.authorize(owner,scene,t,confirmed=confirmed)
  s.authorize('alice',scene,token,confirmed=True)
  self.assertEqual(s.tick(scene,**args),.04)
  with self.assertRaises(ValueError):s.authorize('alice',scene,token,confirmed=True)
 def test_stale_force_lost_grip_bad_reading_emergency_or_new_map_stop(self):
  for condition in ('stale','force','torque','distance','grip','nan','emergency','map','epoch','direction','clearance','slip'):
   with self.subTest(condition=condition):
    s,now,scene=self.fixture();self.grip(s,now)
    token=s.confirm_grip('alice',scene);s.authorize('alice',scene,token,confirmed=True)
    args=dict(travel_m=0.,opening_m=0.,clearance_ok=True,direction_ok=True)
    self.assertEqual(s.tick(scene,**args),.04)
    if condition=='stale':now[0]+=.6
    elif condition in ('force','torque','distance','grip','nan'):
     s.observe(grip=condition!='grip',force_n=10. if condition=='force' else float('nan') if condition=='nan' else 1.,
       torque_nm=2. if condition=='torque' else .1,hand_error_m=.1 if condition=='distance' else .01)
    elif condition=='emergency':args['emergency']=True
    elif condition=='map':scene={**scene,'map_id':'b'}
    elif condition=='epoch':scene={**scene,'epoch':4}
    elif condition=='direction':args['direction_ok']=False
    elif condition=='clearance':args['clearance_ok']=False
    elif condition=='slip':args['travel_m']=.1
    self.assertEqual(s.tick(scene,**args),0.);self.assertEqual(s.state,'interrupted')
 def test_stale_waiting_consent_cannot_start_after_sensor_recovers(self):
  s,now,scene=self.fixture();self.grip(s,now);token=s.confirm_grip('alice',scene)
  now[0]+=.6
  with self.assertRaises(ValueError):s.authorize('alice',scene,token,confirmed=True)
  self.grip(s,now)
  with self.assertRaises(ValueError):s.authorize('alice',scene,token,confirmed=True)
 def test_first_failed_pull_sample_is_retained_after_contact_recovers(self):
  s,now,scene=self.fixture();self.grip(s,now)
  token=s.confirm_grip('alice',scene);s.authorize('alice',scene,token,confirmed=True)
  args=dict(travel_m=0.,opening_m=0.,clearance_ok=True,direction_ok=True)
  self.assertEqual(s.tick(scene,**args),.04)
  s.observe(grip=False,force_n=5.5,torque_nm=.1,hand_error_m=.02)
  self.grip(s,now)

  fault=s.snapshot('alice')['feedback_fault']
  self.assertEqual(fault, {
      'stage':'pulling','violations':['contact_lost','force_limit'],
      'grip':False,'force_n':5.5,'torque_nm':.1,'hand_error_m':.02,
  })
  self.assertEqual(s.snapshot('alice')['force_n'],1.)
  self.assertIn('deixou de confirmar a pegada',s.snapshot('alice')['detail'])
  self.assertIn('força medida no punho excedeu',s.snapshot('alice')['detail'])
  self.assertEqual(s.snapshot('bob'),{'state':'unavailable'})
  fault['violations'].clear()
  self.assertEqual(s.snapshot('alice')['feedback_fault']['violations'],['contact_lost','force_limit'])
  self.assertEqual(s.tick(scene,**args),0.)
  s.begin('alice',scene,.3)
  self.assertIsNone(s.snapshot('alice').get('feedback_fault'))
 def test_completion_zeroes_request_and_keeps_next_movement_unapproved(self):
  s,now,scene=self.fixture();self.grip(s,now);token=s.confirm_grip('alice',scene)
  s.authorize('alice',scene,token,confirmed=True)
  args=dict(clearance_ok=True,direction_ok=True)
  self.assertEqual(s.tick(scene,travel_m=0.,opening_m=0.,**args),.04)
  self.assertEqual(s.tick(scene,travel_m=.31,opening_m=.3,**args),0.)
  self.assertEqual(s.state,'complete')
  self.assertEqual(s.tick(scene,travel_m=.4,opening_m=.4,**args),0.)
 def test_public_grip_does_not_reuse_stale_true_contact(self):
  s,now,scene=self.fixture();self.grip(s,now)
  self.assertTrue(s.snapshot('alice')['grip_confirmed'])
  now[0]+=.6
  self.assertFalse(s.snapshot('alice')['grip_confirmed'])
  self.assertGreater(s.snapshot('alice')['feedback_age_s'],.5)
 def test_profile_must_be_explicit_and_bounded(self):
  for values in [dict(force_n=0.),dict(speed_mps=.2),dict(force_n=float('nan')),dict(distance_m=2.)]:
   limits=dict(force_n=5.,torque_nm=1.,hand_error_m=.05,speed_mps=.04,distance_m=.4,slip_m=.06)
   with self.assertRaises(ValueError):PullLimits(**{**limits,**values})

 def test_feedback_gap_needs_a_new_stable_grip(self):
  s,now,scene=self.fixture();self.grip(s,now);now[0]+=.6
  s.observe(grip=True,force_n=1.,torque_nm=.1,hand_error_m=.01)
  with self.assertRaises(ValueError):s.confirm_grip('alice',scene)
  self.grip(s,now);self.assertTrue(s.confirm_grip('alice',scene))

 def test_normal_motion_is_inhibited_while_arm_is_extended_or_feedback_missing(self):
  now=[1.];gate=ArmEnvelopeInterlock(required=True,clock=lambda:now[0])
  self.assertEqual(gate.reason(),'arm_feedback_stale')
  gate.observe(gate.names,[0.,0.,-1.57,0.]);self.assertIsNone(gate.reason())
  gate.observe(gate.names,[-1.57,-1.57,0.,0.]);self.assertEqual(gate.reason(),'arm_deployed')
  now[0]+=.5;self.assertEqual(gate.reason(),'arm_feedback_stale')
  gate.observe(['occupant_shoulder_yaw'],[0.]);self.assertEqual(gate.reason(),'arm_deployed')
  gate.observe(gate.names,[0.,0.,-1.57,.5]);self.assertEqual(gate.reason(),'arm_deployed')
  gate.observe(gate.names,[0.,0.,-1.57,0.]);self.assertIsNone(gate.reason())
  optional=ArmEnvelopeInterlock();self.assertIsNone(optional.reason())
  optional.observe(optional.names,[-1.57,-1.57,0.,0.]);self.assertEqual(optional.reason(),'arm_deployed')


if __name__=='__main__':unittest.main()
