"""Measured low-force contact is still an approach fault, never a grip."""
import unittest
from core.approach_contact import ApproachContactGuard


class ApproachContactTests(unittest.TestCase):
    def test_recorded_contact_below_force_limit_still_interrupts_the_approach(self):
        import json
        from pathlib import Path
        sample=json.loads((Path(__file__).resolve().parents[1]/'nara-sim/tests/fixtures/early_handle_contact.json').read_text())['first_contact']
        self.assertLess(sample['force_n'],8.)
        gate=ApproachContactGuard()
        for pad,contact in sample['contacts'].items():
            gate.observe(pad,hit=contact['hit'],pairs=contact['pairs'])
        with self.assertRaises(RuntimeError):gate.check()

    def test_transient_contact_latches_before_grasp_and_cannot_recover_by_disappearing(self):
        gate=ApproachContactGuard()
        gate.observe('front',hit=True,pairs=[('finger','external-component')])
        gate.observe('front',hit=False)
        with self.assertRaises(RuntimeError):gate.check()
        with self.assertRaises(RuntimeError):gate.begin_grasp()
        self.assertEqual(gate.fault['pairs'],[['finger','external-component']])

    def test_empty_contact_during_approach_and_contact_in_explicit_grasp_are_distinct(self):
        gate=ApproachContactGuard();gate.observe('front',hit=False);gate.check()
        gate.begin_grasp();gate.observe('front',hit=True)
        gate.check();self.assertIsNone(gate.fault)

    def test_self_contact_is_not_ignored_during_approach(self):
        gate=ApproachContactGuard()
        gate.observe('front',hit=True,pairs=[('robot::finger','robot::chassis')])
        with self.assertRaises(RuntimeError):gate.check()

    def test_freshness_watchdog_fails_closed_when_required_pads_missing_or_stale(self):
        now = [100.0]
        gate = ApproachContactGuard(
            required_pads=('front', 'back'),
            freshness_ttl_s=0.15,
            clock=lambda: now[0],
        )
        # No observations yet -> fail closed
        self.assertFalse(gate.is_fresh())
        with self.assertRaises(RuntimeError):
            gate.check()
        self.assertEqual(gate.fault['reason'], 'contact_feedback_missing')

        # Fresh guard with only one pad observed -> missing back pad fails closed
        gate = ApproachContactGuard(
            required_pads=('front', 'back'),
            freshness_ttl_s=0.15,
            clock=lambda: now[0],
        )
        gate.observe('front', hit=False)
        self.assertFalse(gate.is_fresh())
        with self.assertRaises(RuntimeError):
            gate.begin_grasp()
        self.assertEqual(gate.fault['reason'], 'contact_feedback_missing')
        self.assertEqual(gate.fault['pad'], 'back')

        # Both pads fresh -> passes; advancing > 0.15 s latches stale fault permanently
        gate = ApproachContactGuard(
            required_pads=('front', 'back'),
            freshness_ttl_s=0.15,
            clock=lambda: now[0],
        )
        gate.observe('front', hit=False)
        gate.observe('back', hit=False)
        self.assertTrue(gate.is_fresh())
        gate.check()

        now[0] += 0.16
        self.assertFalse(gate.is_fresh())
        with self.assertRaises(RuntimeError):
            gate.check()
        self.assertEqual(gate.fault['reason'], 'contact_feedback_stale')
        # Subsequent fresh readings must NOT clear a latched approach fault
        gate.observe('front', hit=False)
        gate.observe('back', hit=False)
        with self.assertRaises(RuntimeError):
            gate.begin_grasp()

    def test_dds_stamp_skew_and_stale_message_handling(self):
        now = [50.0]
        gate = ApproachContactGuard(
            required_pads=('front', 'back'),
            freshness_ttl_s=0.15,
            clock=lambda: now[0],
        )
        # Bounded -15 ms /clock jitter refreshes cleanly
        gate.observe('front', hit=False, stamp_s=10.015, now_s=10.000)
        gate.observe('back', hit=False, stamp_s=9.950, now_s=10.000)
        gate.check()
        self.assertTrue(gate.status()['all_pads_fresh'])

        # Stale DDS stamp (age 0.20 s) and excessive future stamp (-0.05 s) must NOT refresh watchdog
        now[0] += 0.16
        gate.observe('front', hit=False, stamp_s=9.96, now_s=10.16)  # 0.20 s stale
        gate.observe('back', hit=False, stamp_s=10.21, now_s=10.16)   # -0.05 s future skew
        status = gate.status()
        self.assertEqual(status['rejected_samples']['front']['reason'], 'stale_stamp')
        self.assertEqual(status['rejected_samples']['back']['reason'], 'future_clock_skew')
        with self.assertRaises(RuntimeError):
            gate.check()

        # Negative control: even a STALE DDS sample reporting hit=True MUST latch contact immediately!
        gate2 = ApproachContactGuard(
            required_pads=('front',),
            freshness_ttl_s=0.15,
            clock=lambda: now[0],
        )
        gate2.observe('front', hit=True, pairs=[('finger', 'handle')], stamp_s=9.50, now_s=10.00)
        self.assertEqual(gate2.fault['reason'], 'unexpected_approach_contact')
        with self.assertRaises(RuntimeError):
            gate2.check()

    def test_non_boolean_contact_reading_and_invalid_config_fail_closed(self):
        with self.assertRaises(ValueError):
            ApproachContactGuard(freshness_ttl_s=0.0)
        with self.assertRaises(ValueError):
            ApproachContactGuard(freshness_ttl_s=1.0)
        gate = ApproachContactGuard(required_pads=('front',))
        gate.observe('front', hit=None)
        self.assertEqual(gate.fault['reason'], 'invalid_contact_reading')
        with self.assertRaises(RuntimeError):
            gate.check()
