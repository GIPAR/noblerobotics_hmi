"""Access policy tests: no Gazebo/ROS; command seam targets only door devices."""
import json,threading,unittest
from unittest.mock import Mock
from core.door_access import DoorAccess,DoorDevice,hash_password


class DoorAccessTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):cls.encoded=hash_password('testing-only-pin')
 def setup_access(self):
  now=[10.];scene={'map_id':'test-map','epoch':1};command=Mock()
  device=DoorDevice(id='test-device',name='Registered actuator',target_topic='/fixture/target',feedback_topic='/fixture/state',joint_name='opening',open_position=1.75,password_hash=self.encoded)
  resolver=lambda device,obs:dict(scene) if obs=='observed-door-1' else None
  access=DoorAccess([device],command,resolver,clock=lambda:now[0]);access.observe(device.id,0.)
  return access,command,now,scene
 def test_invalid_password_or_unbound_observation_never_commands_device(self):
  access,command,_,_=self.setup_access()
  for password,observation in [('wrong','observed-door-1'),('testing-only-pin','invented-id')]:
   with self.assertRaises(ValueError):access.start('test-device','owner',password,observation)
  command.assert_not_called()
 def test_authorized_open_requires_feedback_and_does_not_claim_free_passage(self):
  access,command,_,_=self.setup_access();op=access.start('test-device','owner','testing-only-pin','observed-door-1')
  self.assertEqual(op['state'],'opening');command.assert_called_once_with('test-device',1.75)
  access.observe('test-device',1.74);access.tick();state=access.snapshot('owner')
  self.assertEqual(state['operations'][0]['state'],'open');self.assertIn('passagem ainda',state['operations'][0]['detail'])
  self.assertNotIn('testing-only-pin',json.dumps(state));self.assertNotIn(self.encoded,json.dumps(state))
 def test_stale_feedback_context_change_and_timeout_hold_then_interrupt(self):
  for reason in ('feedback','context','timeout'):
   access,command,now,scene=self.setup_access();access.start('test-device','owner','testing-only-pin','observed-door-1')
   if reason=='feedback':now[0]+=1
   if reason=='context':scene['map_id']='new-map'
   if reason=='timeout':now[0]+=26;access.observe('test-device',.4)
   access.tick();self.assertEqual(access.snapshot('owner')['operations'][0]['state'],'interrupted')
   # A stale position is not a safe hold target. No stop primitive exists on
   # this Float64 interface, so loss of feedback must not issue another target.
   self.assertEqual(command.call_count,1 if reason=='feedback' else 2)
 def test_owner_cancel_does_not_implicitly_close_and_another_owner_cannot_cancel(self):
  access,command,_,_=self.setup_access();op=access.start('test-device','owner','testing-only-pin','observed-door-1');access.observe('test-device',.35)
  with self.assertRaises(ValueError):access.cancel(op['id'],'other')
  result=access.cancel(op['id'],'owner');self.assertEqual(result['state'],'canceled');command.assert_called_with('test-device',.35)
  self.assertEqual(access.snapshot('other')['operations'],[])
 def test_opening_continuity_cannot_block_feedback_or_override_cancel(self):
  for cancel in (False, True):
   with self.subTest(cancel=cancel):
    access,command,now,scene=self.setup_access()
    op=access.start('test-device','owner','testing-only-pin','observed-door-1')
    checking=threading.Event();release=threading.Event();updated=threading.Event()
    def continuity(*_):
     checking.set();release.wait(2.);return scene
    access.continuity=continuity
    def receive_feedback():
     now[0]+=.7;access.observe('test-device',1.74)
     if cancel:access.cancel(op['id'],'owner')
     updated.set()
    tick=threading.Thread(target=access.tick);writer=threading.Thread(target=receive_feedback)
    tick.start();writer.start()
    try:
     self.assertTrue(checking.wait(1.))
     self.assertTrue(updated.wait(.3),'Continuity held the feedback lock')
    finally:
     release.set();tick.join(2.);writer.join(2.)
    result=access.snapshot('owner')['operations'][0]
    self.assertEqual(result['state'],'canceled' if cancel else 'open')
    self.assertEqual(command.call_count,2 if cancel else 1)
 def test_cancel_with_stale_feedback_never_commands_old_position(self):
  access,command,now,_=self.setup_access();op=access.start('test-device','owner','testing-only-pin','observed-door-1')
  now[0]+=1.
  result=access.cancel(op['id'],'owner')
  self.assertEqual(result['state'],'canceled');command.assert_called_once_with('test-device',1.75)
  self.assertIn('não confirmada',result['detail'])
 def test_feedback_expiring_during_opening_preflight_cannot_start_motion(self):
  access,command,now,scene=self.setup_access()
  def slow_resolution(*_):
   now[0]+=.7;return scene
  access.resolve=slow_resolution
  with self.assertRaisesRegex(ValueError,'Sem retorno recente'):
   access.start('test-device','owner','testing-only-pin','observed-door-1')
  command.assert_not_called()
 def test_rate_limit_is_per_device_not_bypassed_by_different_owner(self):
  access,command,_,_=self.setup_access()
  for i in range(5):
   with self.assertRaises(ValueError):access.start('test-device',str(i),'wrong','observed-door-1')
  with self.assertRaisesRegex(ValueError,'Aguarde'):access.start('test-device','owner','testing-only-pin','observed-door-1')
  command.assert_not_called()

 def test_start_does_not_block_feedback_during_slow_resolve(self):
  access,command,now,scene=self.setup_access()
  entered=threading.Event();release=threading.Event();observed=threading.Event()
  def slow_resolve(device_id,observation_id):
   entered.set();release.wait(2.);return dict(scene)
  access.resolve=slow_resolve
  results=[]
  def run_start():
   results.append(access.start('test-device','owner','testing-only-pin','observed-door-1'))
  def push_feedback():
   self.assertTrue(entered.wait(1.))
   access.observe('test-device',.05)
   observed.set()
  t_start=threading.Thread(target=run_start)
  t_fb=threading.Thread(target=push_feedback)
  t_start.start();t_fb.start()
  try:
   self.assertTrue(observed.wait(.3),'start() held self.lock during resolve()')
  finally:
   release.set();t_start.join(2.);t_fb.join(2.)
  self.assertEqual(len(results),1)
  self.assertEqual(results[0]['state'],'opening')
  command.assert_called_once_with('test-device',1.75)

 def test_set_password_does_not_block_feedback_during_persist_io_and_isolates_credentials(self):
  access,command,_,_=self.setup_access()
  entered=threading.Event();release=threading.Event();observed=threading.Event()
  persisted=[]
  def slow_persist(devices):
   entered.set();release.wait(2.);persisted.append(devices)
  def run_pw():
   access.set_password('test-device','brand-new-secret',persist=slow_persist)
  def push_feedback():
   self.assertTrue(entered.wait(1.))
   access.observe('test-device',.12)
   observed.set()
  t_pw=threading.Thread(target=run_pw)
  t_fb=threading.Thread(target=push_feedback)
  t_pw.start();t_fb.start()
  try:
   self.assertTrue(observed.wait(.3),'set_password() held self.lock during persist I/O')
  finally:
   release.set();t_pw.join(2.);t_fb.join(2.)
  self.assertEqual(len(persisted),1)
  # Old password fails, new password succeeds, and neither secret nor hash leaks.
  with self.assertRaises(ValueError):
   access.start('test-device','owner','testing-only-pin','observed-door-1')
  op=access.start('test-device','owner','brand-new-secret','observed-door-1')
  self.assertEqual(op['state'],'opening')
  snap=json.dumps(access.snapshot('owner'))
  self.assertNotIn('brand-new-secret',snap)
  self.assertNotIn('scrypt$',snap)

 def test_command_failure_in_start_does_not_leave_stuck_opening_operation(self):
  access,command,_,_=self.setup_access()
  command.side_effect=RuntimeError('DDS publish failure')
  with self.assertRaises(RuntimeError):
   access.start('test-device','owner','testing-only-pin','observed-door-1')
  self.assertEqual(access.snapshot('owner')['operations'],[])
  # Recovery once transport works again.
  command.side_effect=None
  op=access.start('test-device','owner','testing-only-pin','observed-door-1')
  self.assertEqual(op['state'],'opening')

 def test_concurrent_wrong_passwords_respect_per_device_rate_limit(self):
  from concurrent.futures import ThreadPoolExecutor
  access,command,_,_=self.setup_access()
  def attempt(i):
   try:
    access.start('test-device',f'user-{i}','wrong-pass','observed-door-1')
    return 'ok'
   except ValueError as exc:
    return str(exc)
  with ThreadPoolExecutor(8) as pool:
   outcomes=list(pool.map(attempt,range(8)))
  self.assertNotIn('ok',outcomes)
  self.assertTrue(any('Aguarde' in msg for msg in outcomes))
  command.assert_not_called()


if __name__=='__main__':unittest.main()
