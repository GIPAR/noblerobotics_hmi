"""Bounded event admission for expensive vision; no ROS or actuator dependency."""
from collections import OrderedDict, deque
from threading import RLock
from time import monotonic
import math


class ViewRequestBudget:
    """Rolling admission, so large rooms do not stop at a lifetime view count.

    Reserve before queue admission and release a rejected reservation. Accepted
    requests retain their cost even if processing later expires or fails. The
    global cap also bounds storage across many revisited room identities.
    """
    def __init__(self,*,limit=12,window_s=300.,max_total=64,clock=monotonic):
        if (isinstance(limit,bool) or not isinstance(limit,int) or limit<1 or
                isinstance(max_total,bool) or not isinstance(max_total,int) or max_total<limit or
                not math.isfinite(window_s) or window_s<=0):raise ValueError('Invalid view budget')
        self.limit=limit;self.window=window_s;self.max_total=max_total;self.clock=clock
        self.lock=RLock();self.records=deque();self.sequence=0

    def _expire(self,now):
        while self.records and now-self.records[0][2]>=self.window:self.records.popleft()

    def snapshot(self,region):
        with self.lock:
            now=self.clock();self._expire(now)
            local=[r for r in self.records if r[1]==region]
            deadlines=[]
            if len(local)>=self.limit:deadlines.append(local[0][2]+self.window)
            if len(self.records)>=self.max_total:deadlines.append(self.records[0][2]+self.window)
            return {'requested_in_window':len(local),'limit':self.limit,'window_s':self.window,
                'remaining':max(0,min(self.limit-len(local),self.max_total-len(self.records))),
                'retry_after_s':round(max(0.,max(deadlines,default=now)-now),3),
                'global_requests_in_window':len(self.records)}

    def acquire(self,region):
        with self.lock:
            if not self.snapshot(region)['remaining']:return None
            self.sequence+=1;self.records.append((self.sequence,region,self.clock()))
            return self.sequence

    def release(self,token):
        with self.lock:self.records=deque(r for r in self.records if r[0]!=token)

    def clear(self):
        with self.lock:self.records.clear()


TIER0_KINDS = frozenset({
    'handle_arrival',
    'handle_view_retry',
    'requested_door_handle',
    'requested_door',
    'room_entry',
})
TIER2_KINDS = frozenset({
    'room_inspection',
    'summary',
    'place_summary',
})
HANDLE_VIEWPOINT_KINDS = frozenset({
    'handle_arrival',
    'handle_view_retry',
    'requested_door_handle',
})
USER_DOOR_INSPECTION_KINDS = frozenset({
    'requested_door',
})


class PerceptionEvents:
    def __init__(
        self,
        *,
        clock=monotonic,
        capacity=4,
        cooldown_s=12.,
        ttl_s=45.,
        cooldown_overrides=None,
        seen_ttl_s=None,
    ):
        self.clock, self.capacity = clock, capacity
        self.cooldown_s, self.ttl_s = cooldown_s, ttl_s
        self.seen_ttl_s = float(seen_ttl_s) if seen_ttl_s is not None else None
        self.cooldown_overrides = {
            kind: 0. for kind in (HANDLE_VIEWPOINT_KINDS | USER_DOOR_INSPECTION_KINDS)
        }
        if cooldown_overrides:
            self.cooldown_overrides.update(cooldown_overrides)
        self.lock = RLock()
        self.pending = deque()
        self.seen = OrderedDict()
        self.last = {}
        self.history = deque(maxlen=24)
        self._seq = 0

    @staticmethod
    def priority_of(kind):
        if kind in TIER0_KINDS:
            return 0
        if kind in TIER2_KINDS:
            return 2
        return 1

    @staticmethod
    def _public_event(event):
        return {k: v for k, v in event.items() if k not in {'_on_evict', '_on_expire'}}

    @staticmethod
    def _run_callbacks(callbacks):
        for callback, public in callbacks:
            if callable(callback):
                try:
                    callback(public)
                except Exception:
                    pass

    def submit_detailed(
        self,
        kind,
        key,
        region,
        payload,
        *,
        priority=None,
        cooldown_s=None,
        bucket=None,
        on_evict=None,
        on_expire=None,
        force_refresh=False,
        allow_same_tier_evict_kinds=(),
    ):
        callbacks = []
        preempted_key = None
        result = None
        with self.lock:
            now = self.clock()
            callbacks.extend(self._expire(now))
            if not force_refresh and key in self.seen:
                result = {'accepted': False, 'reason': 'duplicate_key', 'preempted_key': None}
            else:
                effective_priority = self.priority_of(kind) if priority is None else int(priority)
                effective_cooldown = (
                    self.cooldown_overrides.get(kind, self.cooldown_s)
                    if cooldown_s is None else float(cooldown_s)
                )
                effective_bucket = (kind, region) if bucket is None else bucket
                if (not force_refresh and effective_cooldown > 0.
                        and now - self.last.get(effective_bucket, -float('inf')) < effective_cooldown):
                    result = {'accepted': False, 'reason': 'cooldown', 'preempted_key': None}
                else:
                    if force_refresh:
                        existing = next((ev for ev in self.pending if ev['key'] == key), None)
                        if existing is not None:
                            self.pending.remove(existing)
                            self.history.append(dict(
                                kind=existing['kind'], key=existing['key'], region=existing['region'],
                                priority=existing['priority'], status='refreshed', preempted_by=kind,
                            ))
                            preempted_key = existing['key']
                            if callable(existing.get('_on_evict')):
                                callbacks.append((existing['_on_evict'], self._public_event(existing)))
                    if len(self.pending) >= self.capacity:
                        lower = [ev for ev in self.pending if ev['priority'] > effective_priority]
                        victim = None
                        if lower:
                            victim = max(lower, key=lambda ev: (ev['priority'], -ev['seq']))
                        elif allow_same_tier_evict_kinds:
                            same_tier = [
                                ev for ev in self.pending
                                if ev['priority'] == effective_priority and ev['kind'] in allow_same_tier_evict_kinds
                            ]
                            if same_tier:
                                victim = min(same_tier, key=lambda ev: ev['seq'])
                        if victim is None:
                            result = {'accepted': False, 'reason': 'queue_full', 'preempted_key': None}
                        else:
                            self.pending.remove(victim)
                            self.history.append(dict(
                                kind=victim['kind'], key=victim['key'], region=victim['region'],
                                priority=victim['priority'], status='preempted', preempted_by=kind,
                            ))
                            preempted_key = victim['key']
                            if callable(victim.get('_on_evict')):
                                callbacks.append((victim['_on_evict'], self._public_event(victim)))
                    if result is None:
                        self.seen[key] = now
                        self.seen.move_to_end(key)
                        while len(self.seen) > 128:
                            self.seen.popitem(last=False)
                        if effective_cooldown > 0.:
                            self.last[effective_bucket] = now
                            if len(self.last) > 128:
                                self.last.pop(next(iter(self.last)))
                        self._seq += 1
                        self.pending.append(dict(
                            kind=kind, key=key, region=region, priority=effective_priority,
                            seq=self._seq, created=now, payload=payload,
                            _on_evict=on_evict, _on_expire=on_expire,
                        ))
                        self.history.append(dict(
                            kind=kind, key=key, region=region, priority=effective_priority, status='queued',
                        ))
                        result = {'accepted': True, 'reason': 'queued', 'preempted_key': preempted_key}
        self._run_callbacks(callbacks)
        return result

    def submit(
        self,
        kind,
        key,
        region,
        payload,
        *,
        priority=None,
        cooldown_s=None,
        bucket=None,
        on_evict=None,
        on_expire=None,
        force_refresh=False,
        allow_same_tier_evict_kinds=(),
    ):
        return bool(self.submit_detailed(
            kind,
            key,
            region,
            payload,
            priority=priority,
            cooldown_s=cooldown_s,
            bucket=bucket,
            on_evict=on_evict,
            on_expire=on_expire,
            force_refresh=force_refresh,
            allow_same_tier_evict_kinds=allow_same_tier_evict_kinds,
        )['accepted'])

    def _expire(self, now):
        kept = deque()
        expired_callbacks = []
        for event in self.pending:
            if now - event['created'] > self.ttl_s:
                self.history.append(dict(
                    kind=event['kind'], key=event['key'], region=event['region'],
                    priority=event['priority'], status='expired',
                ))
                if callable(event.get('_on_expire')):
                    expired_callbacks.append((event['_on_expire'], self._public_event(event)))
            else:
                kept.append(event)
        self.pending = kept
        if self.seen_ttl_s is not None:
            pending_keys = {ev['key'] for ev in self.pending}
            stale_keys = [
                k for k, ts in self.seen.items()
                if k not in pending_keys and now - ts > self.seen_ttl_s
            ]
            for k in stale_keys:
                self.seen.pop(k, None)
        return expired_callbacks

    def find_pending(self, predicate):
        """Return public view of first matching pending event without mutating queue."""
        callbacks = []
        match = None
        with self.lock:
            callbacks.extend(self._expire(self.clock()))
            for event in self.pending:
                public = self._public_event(event)
                if predicate(public):
                    match = public
                    break
        self._run_callbacks(callbacks)
        return match

    def take(self, *, kinds=None):
        callbacks = []
        taken = None
        with self.lock:
            callbacks.extend(self._expire(self.clock()))
            candidates = (
                [ev for ev in self.pending if ev['kind'] in kinds]
                if kinds is not None else list(self.pending)
            )
            if candidates:
                event = min(candidates, key=lambda ev: (ev['priority'], ev['seq']))
                self.pending.remove(event)
                self.history.append(dict(
                    kind=event['kind'], key=event['key'], region=event['region'],
                    priority=event['priority'], status='dispatched',
                ))
                taken = self._public_event(event)
        self._run_callbacks(callbacks)
        return taken

    def has_pending(self, kinds=None, *, max_priority=None):
        callbacks = []
        found = False
        with self.lock:
            callbacks.extend(self._expire(self.clock()))
            if kinds is not None:
                found = any(ev['kind'] in kinds for ev in self.pending)
            elif max_priority is not None:
                found = any(ev['priority'] <= max_priority for ev in self.pending)
            else:
                found = bool(self.pending)
        self._run_callbacks(callbacks)
        return found

    def has_pending_tier(self, max_tier=0):
        return self.has_pending(max_priority=max_tier)

    def drop_matching(self, predicate, *, status='dropped'):
        callbacks = []
        dropped = 0
        with self.lock:
            callbacks.extend(self._expire(self.clock()))
            kept = deque()
            for event in self.pending:
                public = self._public_event(event)
                if predicate(public):
                    dropped += 1
                    self.history.append(dict(
                        kind=event['kind'], key=event['key'], region=event['region'],
                        priority=event['priority'], status=status,
                    ))
                    if callable(event.get('_on_evict')):
                        callbacks.append((event['_on_evict'], public))
                else:
                    kept.append(event)
            self.pending = kept
        self._run_callbacks(callbacks)
        return dropped

    def snapshot(self):
        with self.lock:
            by_tier = {0: 0, 1: 0, 2: 0}
            for ev in self.pending:
                tier = ev['priority']
                by_tier[tier] = by_tier.get(tier, 0) + 1
            return {
                'pending': len(self.pending),
                'pending_by_tier': by_tier,
                'events': [dict(item) for item in self.history],
            }

    def clear(self):
        callbacks = []
        with self.lock:
            for event in self.pending:
                if callable(event.get('_on_expire')):
                    callbacks.append((event['_on_expire'], self._public_event(event)))
            self.pending.clear();self.seen.clear();self.last.clear();self.history.clear()
        self._run_callbacks(callbacks)
