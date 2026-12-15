"""Latch any contact or contact-telemetry dropout before an explicitly completed gripper approach.

This gate has no motor authority. Force, feedback freshness and base interlocks
remain independent. A planned grasp phase must be entered by the robot adapter,
never by language or by interpreting a low measured force as permission.
"""
from __future__ import annotations

import math
import threading
import time


class ApproachContactGuard:
    DEFAULT_FRESHNESS_TTL_S = .15
    MAX_CLOCK_SKEW_S = .02

    def __init__(
        self,
        *,
        required_pads=(),
        freshness_ttl_s=None,
        clock=time.monotonic,
        max_clock_skew_s=MAX_CLOCK_SKEW_S,
    ):
        pads = tuple(str(p) for p in required_pads)
        if freshness_ttl_s is None and pads:
            freshness_ttl_s = self.DEFAULT_FRESHNESS_TTL_S
        if freshness_ttl_s is not None:
            if (
                not isinstance(freshness_ttl_s, (int, float))
                or isinstance(freshness_ttl_s, bool)
                or not math.isfinite(freshness_ttl_s)
                or not 0. < float(freshness_ttl_s) <= .5
            ):
                raise ValueError('freshness_ttl_s must be finite and in (0, 0.5] seconds')
            freshness_ttl_s = float(freshness_ttl_s)
        if (
            not isinstance(max_clock_skew_s, (int, float))
            or isinstance(max_clock_skew_s, bool)
            or not math.isfinite(max_clock_skew_s)
            or not 0. <= float(max_clock_skew_s) <= .05
        ):
            raise ValueError('max_clock_skew_s must be finite and in [0, 0.05] seconds')
        self.lock = threading.RLock()
        self.approaching = True
        self.fault = None
        self.required_pads = pads
        self.freshness_ttl_s = freshness_ttl_s
        self.max_clock_skew_s = float(max_clock_skew_s)
        self.clock = clock
        self._observed_at: dict[str, float] = {}
        self._rejected_samples: dict[str, dict[str, object]] = {}

    def observe(self, pad, *, hit, pairs=(), stamp_s=None, now_s=None):
        pad_name = str(pad)
        with self.lock:
            if not isinstance(hit, bool):
                if self.approaching and self.fault is None:
                    self.fault = {
                        'reason': 'invalid_contact_reading',
                        'pad': pad_name,
                        'pairs': [],
                    }
                return
            # A delayed or skewed DDS contact sample is ALWAYS evidence of
            # premature contact, never ignored or treated as fresh authority.
            if self.approaching and hit and self.fault is None:
                self.fault = {
                    'reason': 'unexpected_approach_contact',
                    'pad': pad_name,
                    'pairs': [list(pair) for pair in pairs],
                }
            ttl = self.freshness_ttl_s if self.freshness_ttl_s is not None else self.DEFAULT_FRESHNESS_TTL_S
            if stamp_s is not None or now_s is not None:
                if (
                    stamp_s is None
                    or now_s is None
                    or isinstance(stamp_s, bool)
                    or isinstance(now_s, bool)
                    or not math.isfinite(float(stamp_s))
                    or not math.isfinite(float(now_s))
                ):
                    self._rejected_samples[pad_name] = {'reason': 'invalid_timestamp'}
                    return
                msg_age = float(now_s) - float(stamp_s)
                if not (-self.max_clock_skew_s <= msg_age <= ttl):
                    self._rejected_samples[pad_name] = {
                        'reason': 'stale_stamp' if msg_age > ttl else 'future_clock_skew',
                        'msg_age_s': msg_age,
                        'ttl_s': ttl,
                    }
                    return
            self._observed_at[pad_name] = float(self.clock())
            self._rejected_samples.pop(pad_name, None)

    def _freshness_violation(self, *, max_age_s=None):
        ttl = self.freshness_ttl_s if max_age_s is None else float(max_age_s)
        if ttl is None:
            return None
        pads = self.required_pads if self.required_pads else tuple(self._observed_at.keys())
        if not pads:
            return {'reason': 'contact_feedback_missing', 'pad': 'any', 'ttl_s': ttl}
        now = float(self.clock())
        for pad in pads:
            if pad not in self._observed_at:
                return {'reason': 'contact_feedback_missing', 'pad': pad, 'ttl_s': ttl}
            age = now - self._observed_at[pad]
            if not (math.isfinite(age) and 0. <= age <= ttl):
                return {'reason': 'contact_feedback_stale', 'pad': pad, 'age_s': float(age), 'ttl_s': ttl}
        return None

    def is_fresh(self, *, max_age_s=None) -> bool:
        """Read-only check whether required contact telemetry is fresh with zero fault."""
        with self.lock:
            if self.fault is not None:
                return False
            ttl = max_age_s if max_age_s is not None else (
                self.freshness_ttl_s if self.freshness_ttl_s is not None else self.DEFAULT_FRESHNESS_TTL_S
            )
            return self._freshness_violation(max_age_s=ttl) is None

    def check(self):
        with self.lock:
            if self.fault is not None:
                reason = self.fault.get('reason')
                pad = self.fault.get('pad', 'unknown')
                if reason == 'unexpected_approach_contact':
                    raise RuntimeError('Contact before planned grasp: ' + str(pad))
                raise RuntimeError(f'Approach contact guard fault ({reason}): {pad}')
            if self.approaching and (self.freshness_ttl_s is not None or self.required_pads):
                violation = self._freshness_violation()
                if violation is not None:
                    self.fault = violation
                    raise RuntimeError(
                        f"Approach contact guard fault ({violation['reason']}): {violation['pad']}"
                    )

    def begin_grasp(self):
        with self.lock:
            self.check()
            self.approaching = False

    def status(self) -> dict[str, object]:
        """Return a thread-safe scalar snapshot for diagnostics / explainability."""
        with self.lock:
            now = float(self.clock())
            ages = {
                pad: float(now - at) for pad, at in self._observed_at.items()
            }
            return {
                'approaching': self.approaching,
                'fault': dict(self.fault) if self.fault is not None else None,
                'required_pads': list(self.required_pads),
                'freshness_ttl_s': self.freshness_ttl_s,
                'pad_ages_s': ages,
                'all_pads_fresh': self.is_fresh() if (self.freshness_ttl_s is not None or self.required_pads or self._observed_at) else False,
                'rejected_samples': {k: dict(v) for k, v in self._rejected_samples.items()},
            }
