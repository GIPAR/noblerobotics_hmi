"""Regression tests for perception, mapping, object grounding, and navigation hygiene."""
from __future__ import annotations

from collections import deque
from concurrent.futures import Future
import ast
import base64
import inspect
import json
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / 'nara-sim/src/smartwheelchair/scripts'
for _p in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import nara_object_grounding as og
from nara_object_grounding import (
    category_key,
    instance_patch,
    is_dynamic_label,
    is_inventory_label,
    is_inventory_object,
    mark_proposal_persistence,
)
from nara_mapping import RGBDMap
from nara_visit_memory import VisitMemory


def _lock_acquirable_from_other_thread(lock) -> bool:
    acquired = [False]

    def _probe():
        ok = lock.acquire(blocking=False)
        acquired[0] = ok
        if ok:
            lock.release()

    worker = threading.Thread(target=_probe)
    worker.start()
    worker.join(timeout=2.0)
    return acquired[0]


def _synthetic_rgbd_object():
    rgb = np.full((120, 160, 3), 245, dtype=np.uint8)
    rgb[35:85, 55:105] = [195, 70, 55]
    depth = np.full((120, 160), 4.0, dtype=np.float32)
    depth[35:85, 55:105] = 2.0
    k = np.array([[100.0, 0.0, 80.0], [0.0, 100.0, 60.0], [0.0, 0.0, 1.0]])
    tf = np.array([[0.0, 0.0, 1.0, 0.0], [-1.0, 0.0, 0.0, 0.0], [0.0, -1.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]])
    box = [0.28, 0.22, 0.72, 0.78]
    return rgb, depth, k, tf, box


# ---------------------------------------------------------------------------
# 1. Multi-word category_key normalization (no first-word truncation)
# ---------------------------------------------------------------------------

def test_category_key_preserves_multiword_categories_and_normalizes_cleanly():
    assert category_key('vaso sanitário') == 'vaso sanitario'
    assert category_key('vaso sanitário') != 'vaso'
    assert category_key('toilet') == category_key('vaso sanitário')
    assert category_key('vase') == category_key('vaso') == 'vaso'
    assert category_key('toilet') != category_key('vase')

    assert category_key('controle remoto') == 'controle remoto'
    assert category_key('remote') == 'controle remoto'
    assert category_key('placa de pare') == 'placa de pare'
    assert category_key('stop_sign') == 'placa de pare'
    assert category_key('stop sign') == 'placa de pare'
    assert category_key('escova de dentes') == 'escova de dentes'
    assert category_key('toothbrush') == 'escova de dentes'

    # Case, accents, articles, punctuation, trailing numbers, and visual color qualifiers
    assert category_key('O Vaso Sanitário 2') == 'vaso sanitario'
    assert category_key('um controle remoto #3') == 'controle remoto'
    assert category_key('Cadeira Azul #1') == 'cadeira'
    assert category_key('cadeira.') == 'cadeira'
    assert category_key('chair') == 'cadeira'

    # Furniture usage/material modifiers collapse to base class while distinct compounds stay distinct
    assert category_key('mesa de jantar') == 'mesa' == category_key('dining_table')
    assert category_key('mesa de madeira') == 'mesa'
    assert category_key('cadeira de escritório') == 'cadeira'
    assert category_key('cadeira giratória') == 'cadeira'
    assert category_key('banco de concreto') == 'banco' == category_key('bench')
    assert category_key('sofá de couro') == 'sofa' == category_key('couch')
    assert category_key('cadeira de rodas') == 'cadeira de rodas'
    assert category_key('wheelchair') == 'cadeira de rodas'
    assert category_key('cadeira de rodas') != 'cadeira'
    assert category_key('guarda-chuva') == 'guarda-chuva' == category_key('umbrella')
    assert category_key('micro-ondas') == 'micro-ondas' == category_key('microwave')
    assert category_key('cachorro-quente') == 'cachorro-quente' == category_key('hot_dog')


# ---------------------------------------------------------------------------
# 2. Transient/dynamic person / pessoa non-furniture semantics
# ---------------------------------------------------------------------------

def test_person_detections_are_transient_and_never_fused_into_static_map():
    rgb, depth, k, tf, box = _synthetic_rgbd_object()
    for human_label in ('person', 'pessoa', 'Pessoas 2', 'pedestrian', 'pedestre'):
        assert is_dynamic_label(human_label) is True
        assert is_inventory_label(human_label) is False
        tagged = mark_proposal_persistence({'label': human_label, 'bbox': box, 'confidence': 0.92})
        assert tagged['dynamic'] is True
        assert tagged['persistent'] is False
        assert is_inventory_object({'label': human_label, 'semantic_status': 'human_confirmed'}) is False
        assert is_inventory_object({'label': 'cadeira', 'dynamic': True, 'persistent': False}) is False

    mapping = RGBDMap()
    proposals = [
        {'label': 'person', 'bbox': box, 'score': 0.94, 'source': 'detector'},
        {'label': 'pessoa', 'bbox': box, 'score': 0.91, 'source': 'vlm_rgbd_instance'},
        {'label': 'cadeira', 'bbox': box, 'score': 0.88, 'source': 'detector'},
    ]
    added = mapping.add_proposals(proposals, depth, k, tf, 'yolox_s_coco', 'map', 1.0, rgb=rgb)
    assert [obj['label'] for obj in added] == ['cadeira']
    assert [obj['label'] for obj in mapping.objects] == ['cadeira']
    assert [obj['label'] for obj in mapping.surface_objects()] == ['cadeira']


# ---------------------------------------------------------------------------
# 3. instance_patch speed, determinism, and zero cv2.setRNGSeed mutation
# ---------------------------------------------------------------------------

def test_instance_patch_fast_depth_mask_never_mutates_cv2_rng():
    src = inspect.getsource(og)
    assert 'setRNGSeed' not in src
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Attribute):
            assert node.attr != 'setRNGSeed'

    rgb, depth, k, tf, box = _synthetic_rgbd_object()
    cv2.setRNGSeed(12345)
    expected_draw = np.empty((1, 8), dtype=np.float64)
    cv2.randu(expected_draw, 0.0, 1.0)
    cv2.setRNGSeed(12345)

    with patch.object(cv2, 'setRNGSeed', side_effect=AssertionError('cv2.setRNGSeed is thread-unsafe')), \
            patch.object(cv2, 'grabCut', wraps=cv2.grabCut) as grabcut_spy:
        t0 = time.perf_counter()
        for _ in range(10):
            patch_out = instance_patch(rgb, depth, k, tf, box)
        elapsed_per_call_ms = (time.perf_counter() - t0) * 1000.0 / 10.0

    actual_draw = np.empty((1, 8), dtype=np.float64)
    cv2.randu(actual_draw, 0.0, 1.0)
    assert patch_out is not None
    assert patch_out['segmentation_method'] == 'depth_connected_foreground'
    assert np.isclose(patch_out['position'][0], 2.0, atol=0.02)
    assert grabcut_spy.call_count == 0
    assert np.array_equal(actual_draw, expected_draw)
    assert elapsed_per_call_ms < 15.0

    # Degenerate depth mask (<15% box seeds on foreground sliver): at most 1 GrabCut call, zero setRNGSeed.
    sliver_rgb = np.full((160, 200, 3), 120, dtype=np.uint8)
    sliver_depth = np.full((160, 200), 4.5, dtype=np.float32)
    # Wall occupying most of box (rejected by wall continuation), small foreground sliver inside box.
    sliver_depth[5:155, 40:150] = 3.2
    sliver_rgb[65:82, 85:105] = [220, 45, 55]
    sliver_depth[65:82, 85:105] = 2.1
    wide_box = [45 / 200, 30 / 160, 145 / 200, 130 / 160]
    with patch.object(cv2, 'setRNGSeed', side_effect=AssertionError('cv2.setRNGSeed forbidden')), \
            patch.object(cv2, 'grabCut', wraps=cv2.grabCut) as fallback_spy:
        _ = instance_patch(sliver_rgb, sliver_depth, k, tf, wide_box)
    assert fallback_spy.call_count <= 1

    # Full-frame [0.0, 0.0, 1.0, 1.0] degenerate box clamps GrabCut rect inside 1-px border safely
    with patch.object(cv2, 'grabCut', wraps=cv2.grabCut) as full_box_spy:
        _ = instance_patch(sliver_rgb, sliver_depth, k, tf, [0.0, 0.0, 1.0, 1.0])
    if full_box_spy.call_count == 1:
        called_small, _, called_rect = full_box_spy.call_args.args[:3]
        sh, sw = called_small.shape[:2]
        assert called_rect[0] >= 1 and called_rect[1] >= 1
        assert called_rect[0] + called_rect[2] <= sw - 1
        assert called_rect[1] + called_rect[3] <= sh - 1


# ---------------------------------------------------------------------------
# 4. _summarize KV-cache protection for nara-pilot* (4096 vs 8192)
# ---------------------------------------------------------------------------

def test_summarize_uses_4096_num_ctx_for_nara_pilot_and_preserves_8192_default(monkeypatch):
    from nara_rgbd_mapping import MappingService

    service = MappingService.__new__(MappingService)
    service.lock = threading.RLock()
    service.generation = 1
    service.suspended = False
    service.status = {}
    service.node = SimpleNamespace(get_logger=lambda: SimpleNamespace(debug=Mock()))

    reply = Mock()
    reply.raise_for_status = Mock()
    reply.json.return_value = {
        'message': {
            'content': json.dumps({
                'room_type': 'sala',
                'name': 'Sala de Convivência',
                'description': 'Sofá e mesa visíveis em duas vistas.',
                'evidence_ids': ['view-1', 'view-2'],
                'evidence_sufficient': True,
                'exploration_action': 'allow_exit',
                'exploration_reason': 'Função identificada.',
            })
        }
    }
    post = Mock(return_value=reply)
    monkeypatch.setattr('nara_rgbd_mapping.requests.post', post)
    memory = SimpleNamespace(apply_summary=Mock())
    req = {'observations': [{'id': 'view-1'}, {'id': 'view-2'}]}

    monkeypatch.delenv('NARA_OLLAMA_NUM_CTX', raising=False)
    monkeypatch.setenv('NARA_LLM_MODEL', 'nara-pilot-q8')
    service._summarize(req, memory, 1)
    assert post.call_args.kwargs['json']['options']['num_ctx'] == 4096

    monkeypatch.setenv('NARA_LLM_MODEL', 'nara-pilot-q4')
    service._summarize(req, memory, 1)
    assert post.call_args.kwargs['json']['options']['num_ctx'] == 4096

    monkeypatch.setenv('NARA_LLM_MODEL', 'qwen2.5:3b')
    service._summarize(req, memory, 1)
    assert post.call_args.kwargs['json']['options']['num_ctx'] == 8192

    monkeypatch.setenv('NARA_LLM_MODEL', 'nara-pilot-q8')
    monkeypatch.setenv('NARA_OLLAMA_NUM_CTX', '6144')
    service._summarize(req, memory, 1)
    assert post.call_args.kwargs['json']['options']['num_ctx'] == 6144


# ---------------------------------------------------------------------------
# 5. Raw un-annotated RGB in record_detector_view & single active COCO detector
# ---------------------------------------------------------------------------

def test_detect_doors_stores_raw_unannotated_rgb_and_suppresses_dual_coco_detector(monkeypatch):
    from nara_closed_doors import ClosedDoorObservations
    from nara_rgbd_mapping import MappingService

    rgb, depth, k, tf, box = _synthetic_rgbd_object()
    # Keep bottom banner strip pure white (245) in raw RGB; HUD annotate() paints
    # a dark green (15, 42, 32) banner across the bottom 25 rows!
    assert float(rgb[-15:, :, :].mean()) > 240.0

    service = MappingService.__new__(MappingService)
    service.lock = threading.RLock()
    service.generation = 1
    service.suspended = False
    service.slam_poses = {}
    service.closed_doors = ClosedDoorObservations()
    service.persistence_status = {'localization': 'current_session'}
    service.status = {}
    service.memory = VisitMemory()
    service.map = RGBDMap()
    service.detection_frames = deque(maxlen=8)
    service.detection_preview = None
    service.future = None
    service._emit_room_transitions = Mock()
    service.door_detector = SimpleNamespace(
        detect=lambda *_a: [],
        visual_candidates=[],
        blocked_frames=[],
        model=None,
        profile='edges',
        error=None,
    )
    preview_calls = []

    def _fake_preview_detect(frame_rgb):
        preview_calls.append(frame_rgb.shape)
        return [
            {'label': 'cadeira', 'confidence': 0.91, 'bbox': box, 'model': 'yolo11n'},
            {'label': 'pessoa', 'confidence': 0.95, 'bbox': [0.05, 0.1, 0.25, 0.9], 'model': 'yolo11n'},
        ]

    service.object_preview_detector = SimpleNamespace(
        detect=_fake_preview_detect,
        model=object(),
        model_name='yolo11n',
        error=None,
    )
    service.object_detector = SimpleNamespace(detect=Mock(return_value=[]), status={'state': 'ready'})

    # (a) Cognitive AI disabled -> ObjectPreviewDetector is the single active detector.
    monkeypatch.setenv('NARA_AI_ENABLED', '0')
    pkt = (rgb, depth, k, tf, 1.0, time.monotonic())
    cap = {'x': 0.0, 'y': 0.0, 'yaw': 0.0, 'frame_id': 'map', 'stamp_s': 1.0}
    service._detect_doors(pkt, cap, service.memory, 1)

    assert len(preview_calls) == 1
    # Live preview keeps transient person (marked dynamic=True, persistent=False) + chair:
    live_by_label = {item['label']: item for item in service.detection_preview['objects']}
    assert set(live_by_label) == {'cadeira', 'pessoa'}
    assert live_by_label['pessoa']['dynamic'] is True
    assert live_by_label['pessoa']['persistent'] is False
    # Persistent RGBDMap fused ONLY the chair, NEVER the person:
    assert [o['label'] for o in service.map.objects] == ['cadeira']

    # HUD preview JPEG has dark banner at the bottom, whereas VisitMemory keyframe has clean raw pixels!
    hud_bgr = cv2.imdecode(np.frombuffer(service.detection_preview['jpeg'], np.uint8), cv2.IMREAD_COLOR)
    assert float(hud_bgr[-10:, :, :].mean()) < 100.0

    assert len(service.memory.keyframes) == 1
    kf_bytes = base64.b64decode(service.memory.keyframes[0]['image'])
    kf_bgr = cv2.imdecode(np.frombuffer(kf_bytes, np.uint8), cv2.IMREAD_COLOR)
    assert float(kf_bgr[-10:, :, :].mean()) > 235.0, 'HUD banner leaked into VisitMemory keyframe!'

    # (b1) In-flight cognitive perception future suppresses concurrent preview detector execution
    monkeypatch.setenv('NARA_AI_ENABLED', '1')
    inflight_future = Future()
    service.future = inflight_future
    service._last_object_preview_at = 0.0
    pkt2 = (rgb, depth, k, tf, 6.0, time.monotonic())
    cap2 = {'x': 2.0, 'y': 0.0, 'yaw': 0.0, 'frame_id': 'map', 'stamp_s': 6.0}
    service._detect_doors(pkt2, cap2, service.memory, 1)
    assert len(preview_calls) == 1, 'Second COCO detector must not run concurrently while self.future is in-flight'

    # (b2) Completed _perception_detect caches live proposals (including transient pessoa) for HUD/detections
    inflight_future.set_result(None)
    service.future = None
    service.object_detector = SimpleNamespace(
        detect=Mock(return_value=[
            {'label': 'cadeira', 'bbox': box, 'score': 0.89, 'source': 'detector', 'detector_model': 'yolox_s_coco'},
            {'label': 'pessoa', 'bbox': [0.05, 0.1, 0.25, 0.9], 'score': 0.96, 'source': 'detector', 'detector_model': 'yolox_s_coco'},
        ]),
        status={'state': 'ready'},
    )
    det_state = {'generation': 1, 'capture': cap2, 'packet': pkt2}
    service._perception_detect(det_state)
    service._detect_doors(pkt2, cap2, service.memory, 1)
    assert len(preview_calls) == 1, 'Fresh cognitive cache must prevent duplicate CPU COCO run on same pose'
    cached_by_label = {item['label']: item for item in service.detection_preview['objects']}
    assert set(cached_by_label) == {'cadeira', 'pessoa'}
    assert cached_by_label['pessoa']['dynamic'] is True
    assert cached_by_label['pessoa']['persistent'] is False
    assert len(service.memory.keyframes) == 1

    # (b3) Idle future + VLM outage cooldown allows 4s preview cadence AND VLM-outage record_detector_view fallback
    service._cached_cognitive_objects = None
    service._last_object_preview_at = 0.0
    service.vlm_retry_after = time.monotonic() + 15.0
    pkt3 = (rgb, depth, k, tf, 12.0, time.monotonic())
    cap3 = {'x': 4.0, 'y': 0.0, 'yaw': 0.0, 'frame_id': 'map', 'stamp_s': 12.0}
    service._detect_doors(pkt3, cap3, service.memory, 1)
    assert len(preview_calls) == 2
    assert len(service.memory.keyframes) == 2

    # (b4) Primary detector marked unavailable falls back to object_preview_detector in _perception_detect
    service.object_detector = SimpleNamespace(
        detect=Mock(return_value=[]),
        status={'state': 'unavailable', 'error': 'FileNotFoundError'},
    )
    assert service._primary_object_detector_ready() is False
    fallback_state = {'generation': 1, 'capture': cap3, 'packet': pkt3}
    service._perception_detect(fallback_state)
    assert len(preview_calls) == 3
    assert {p['label'] for p in fallback_state['detector_proposals']} == {'cadeira', 'pessoa'}


# ---------------------------------------------------------------------------
# 6. Lock release in RGBDMap.find_correspondence & NavigationService TF/DDS
# ---------------------------------------------------------------------------

def test_find_correspondence_and_add_proposals_release_map_lock_during_scoring():
    rgb, depth, k, tf, box = _synthetic_rgbd_object()
    mapping = RGBDMap()
    mapping.add_proposals([{'label': 'cadeira', 'bbox': box, 'source': 'detector'}], depth, k, tf, 'yolox', 'map', 1.0, rgb=rgb)
    prior_patch = mapping.objects[0]['instance_evidence'][0]

    lock_free_events = []
    orig_shared = og.shared_surface_support

    def _probing_shared(left, right, *args, **kwargs):
        lock_free_events.append(_lock_acquirable_from_other_thread(mapping.lock))
        return orig_shared(left, right, *args, **kwargs)

    with patch.object(og, 'shared_surface_support', side_effect=_probing_shared):
        matched = mapping.find_correspondence('cadeira', prior_patch['position'], instance=prior_patch)
        assert matched is not None and matched['id'] == 'object-1'
        assert lock_free_events and all(lock_free_events)

        lock_free_events.clear()
        updated = mapping.add_proposals(
            [{'label': 'cadeira', 'bbox': box, 'source': 'detector'}],
            depth, k, tf, 'yolox', 'map', 2.0, rgb=rgb,
        )
        assert len(updated) == 1 and updated[0]['observations'] == 2
        assert lock_free_events and all(lock_free_events)

    # Concurrent add_proposals on empty map retries via _objects_rev without duplicating IDs
    concurrent_map = RGBDMap()
    barrier = threading.Barrier(2)
    orig_find = concurrent_map.find_correspondence
    synced = [False]
    sync_lock = threading.Lock()

    def _barrier_find(*args, **kwargs):
        with sync_lock:
            first_wave = not synced[0]
        if first_wave:
            try:
                barrier.wait(timeout=2.0)
            except threading.BrokenBarrierError:
                pass
            with sync_lock:
                synced[0] = True
        return orig_find(*args, **kwargs)

    with patch.object(concurrent_map, 'find_correspondence', side_effect=_barrier_find):
        results = []
        threads = [
            threading.Thread(
                target=lambda s=stamp: results.append(
                    concurrent_map.add_proposals(
                        [{'label': 'cadeira', 'bbox': box, 'source': 'detector'}],
                        depth, k, tf, 'yolox', 'map', s, rgb=rgb,
                    )
                )
            )
            for stamp in (1.0, 2.0)
        ]
        for th in threads:
            th.start()
        for th in threads:
            th.join(timeout=5.0)
    assert len(concurrent_map.objects) == 1
    assert concurrent_map.objects[0]['observations'] == 2

    # Pathological writer mutating _objects_rev on every unlocked call terminates in <=4 attempts (no livelock)
    livelock_map = RGBDMap()
    real_find = livelock_map.find_correspondence
    find_calls = [0]

    def _adversarial_find(*args, **kwargs):
        find_calls[0] += 1
        with livelock_map.lock:
            livelock_map._objects_rev += 1
        return real_find(*args, **kwargs)

    with patch.object(livelock_map, 'find_correspondence', side_effect=_adversarial_find):
        out = livelock_map.add_proposals(
            [{'label': 'cadeira', 'bbox': box, 'source': 'detector'}],
            depth, k, tf, 'yolox', 'map', 1.0, rgb=rgb,
        )
    assert len(out) == 1
    assert find_calls[0] == 4

    # _rebase_semantics increments target_map._objects_rev when rebasing anchored objects
    from nara_rgbd_mapping import MappingService

    rebase_svc = MappingService.__new__(MappingService)
    rebase_svc.lock = threading.RLock()
    rebase_svc.slam_poses = {7: {'x': 1.0, 'y': 0.5, 'yaw': 0.0}}
    anchored_map = RGBDMap()
    anchored_map.objects = [{
        'id': 'object-1',
        'label': 'cadeira',
        'x': 2.0,
        'y': 0.0,
        'z': 0.5,
        'slam_anchor': {'id': 7, 'pose': {'x': 0.0, 'y': 0.0, 'yaw': 0.0}},
        'anchor_position': {'x': 2.0, 'y': 0.0},
    }]
    rev_before = anchored_map._objects_rev
    rebase_svc._rebase_semantics(VisitMemory(), anchored_map)
    assert anchored_map._objects_rev == rev_before + 1
    assert np.isclose(anchored_map.objects[0]['x'], 3.0)


def test_navigation_send_and_continue_aligned_approach_release_node_lock_across_tf_and_dds():
    import rclpy.time
    from nara_navigation import NavigationService

    nav = NavigationService.__new__(NavigationService)
    now = rclpy.time.Time.from_msg(rclpy.time.Time(seconds=30).to_msg())
    tf_msg = SimpleNamespace(
        header=SimpleNamespace(stamp=now.to_msg()),
        transform=SimpleNamespace(
            translation=SimpleNamespace(x=0.01, y=0.01),
            rotation=SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0),
        ),
    )

    node_lock = threading.RLock()
    lock_free_probes = []

    def _lookup_tf(*_args, **_kwargs):
        lock_free_probes.append(('tf', _lock_acquirable_from_other_thread(node_lock)))
        return tf_msg

    def _server_ready():
        lock_free_probes.append(('dds_ready', _lock_acquirable_from_other_thread(node_lock)))
        return True

    def _send_goal(*_args, **_kwargs):
        lock_free_probes.append(('dds_send', _lock_acquirable_from_other_thread(node_lock)))
        return Future()

    nav.node = SimpleNamespace(
        lock=node_lock,
        motion_epoch=5,
        stop_requested=False,
        last_scan_time=time.monotonic(),
        mapping=SimpleNamespace(tf=SimpleNamespace(lookup_transform=_lookup_tf), generation=1),
        get_clock=lambda: SimpleNamespace(now=lambda: now),
    )
    nav.lock = threading.RLock()
    nav.ns = '/noblenara/alfa'
    nav.frame = 'noblenara/alfa/map'
    nav.client = SimpleNamespace(server_is_ready=_server_ready, send_goal_async=_send_goal)
    nav.follow_client = SimpleNamespace(server_is_ready=_server_ready, send_goal_async=_send_goal)
    nav.navigator_active = True
    nav.status = 'idle'
    nav.detail = ''
    nav.token = 0
    nav.handle = None
    nav.goal = None
    nav.feedback = {}
    nav.plan = []
    nav.events = []
    nav.cancel_requested = False
    nav.cancel_time = 0.0
    nav.safe_time = 0.0
    nav.sent_time = 0.0
    nav.grid = np.zeros((100, 100), dtype=np.int8)
    nav.meta = {'origin': [-5.0, -5.0], 'resolution': 0.1}
    nav.costmap_snapshot = lambda: (nav.grid, nav.meta)

    ok, detail = nav.send(0.0, 0.0, 0.0, expected_epoch=5, _aligned_approach=('table', (0.6, 0.0, 0.0)))
    assert ok, detail
    assert nav.handle is None
    assert ('dds_ready', True) in lock_free_probes
    assert ('tf', True) in lock_free_probes
    assert ('dds_send', True) in lock_free_probes
    assert all(unlocked for _, unlocked in lock_free_probes)

    # Stage-2 _continue_aligned_approach also keeps node.lock free across DDS/TF
    lock_free_probes.clear()
    nav.status = 'settling'
    nav._continue_aligned_approach(nav.token, 5)
    assert nav.status == 'sending'
    assert nav.events[-1]['event'] == 'EVENT_TABLE_ALIGNED'
    assert ('dds_ready', True) in lock_free_probes
    assert ('tf', True) in lock_free_probes
    assert ('dds_send', True) in lock_free_probes
    assert all(unlocked for _, unlocked in lock_free_probes)

    # AST check: NavigationService defines send() exactly once (no duplicate stub)
    import nara_navigation as nav_mod

    nav_tree = ast.parse(inspect.getsource(nav_mod))
    nav_cls = next(n for n in nav_tree.body if isinstance(n, ast.ClassDef) and n.name == 'NavigationService')
    send_defs = [n for n in nav_cls.body if isinstance(n, ast.FunctionDef) and n.name == 'send']
    assert len(send_defs) == 1

    # Concurrent stop_requested before send_goal_async aborts without dispatching orphan Nav2 goal
    nav.status = 'idle'
    dds_sent_after_stop = []
    nav.client = SimpleNamespace(
        server_is_ready=lambda: True,
        send_goal_async=lambda *_a, **_kw: dds_sent_after_stop.append(True) or Future(),
    )
    orig_bump = nav._bump_rev

    def _stop_on_bump():
        orig_bump()
        if nav.status == 'sending':
            nav.node.stop_requested = True
            nav.node.motion_epoch += 1

    with patch.object(nav, '_bump_rev', side_effect=_stop_on_bump):
        ok_stop, _ = nav.send(0.0, 0.0, 0.0, expected_epoch=5)
    assert ok_stop is False
    assert dds_sent_after_stop == []
    assert nav.status == 'canceled'

    # Concurrent stop_requested before follow_client.send_goal_async in _continue_aligned_approach also aborts
    nav.node.stop_requested = False
    nav.node.motion_epoch = 6
    nav.token = 7
    nav.status = 'settling'
    nav.goal = {'x': 0.0, 'y': 0.0, 'yaw': 0.0, 'frame_id': nav.frame}
    nav.aligned_approach = ('table', (0.6, 0.0, 0.0))
    nav.alignment_generation = 1
    nav.cancel_requested = False
    follow_sent_after_stop = []
    nav.follow_client = SimpleNamespace(
        server_is_ready=lambda: True,
        send_goal_async=lambda *_a, **_kw: follow_sent_after_stop.append(True) or Future(),
    )
    with patch.object(nav, '_bump_rev', side_effect=_stop_on_bump):
        nav._continue_aligned_approach(7, 6)
    assert follow_sent_after_stop == []
    assert nav.status == 'canceled'

    # Late goal acceptance after E-Stop latches requires_stop=True if cancel_goal_async fails or is unacknowledged
    for mode in ('empty_goals', 'cancel_raises'):
        nav.node.stop_requested = True
        nav.node.motion_epoch = 10
        nav.token = 9
        nav.status = 'sending'
        nav.requires_stop = False
        if mode == 'empty_goals':
            cancel_fut = Future()
            cancel_fut.set_result(SimpleNamespace(goals_canceling=[]))
            cancel_mock = Mock(return_value=cancel_fut)
        else:
            cancel_mock = Mock(side_effect=RuntimeError('dds transport lost'))
        late_handle = SimpleNamespace(
            accepted=True,
            cancel_goal_async=cancel_mock,
            get_result_async=Mock(return_value=Future()),
        )
        acc_fut = Future()
        acc_fut.set_result(late_handle)
        nav._accepted(acc_fut, token=9, epoch=8)
        assert nav.status == 'failed'
        assert nav.requires_stop is True


def test_navigation_path_cost_enforces_path_validator_against_doorway_crossing():
    import rclpy.time
    from action_msgs.msg import GoalStatus
    from backend.agent.door_crossing import path_stays_on_side
    from nara_navigation import NavigationService

    now = rclpy.time.Time.from_msg(rclpy.time.Time(seconds=40).to_msg())
    nav = NavigationService.__new__(NavigationService)
    nav.node = SimpleNamespace(
        lock=threading.RLock(),
        motion_epoch=3,
        stop_requested=False,
        reset_in_progress=False,
        get_clock=lambda: SimpleNamespace(now=lambda: now),
    )
    nav.lock = threading.RLock()
    nav.frame = 'noblenara/alfa/map'

    def _make_planner(xy_points):
        poses = [
            SimpleNamespace(
                pose=SimpleNamespace(
                    position=SimpleNamespace(x=float(px), y=float(py)),
                    orientation=SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0),
                )
            )
            for px, py in xy_points
        ]
        path_msg = SimpleNamespace(header=SimpleNamespace(frame_id='noblenara/alfa/map'), poses=poses)
        res_fut = Future()
        res_fut.set_result(
            SimpleNamespace(
                status=GoalStatus.STATUS_SUCCEEDED,
                result=SimpleNamespace(error_code=0, path=path_msg),
            )
        )
        goal_handle = SimpleNamespace(
            accepted=True,
            get_result_async=lambda: res_fut,
            cancel_goal_async=Mock(),
        )
        send_fut = Future()
        send_fut.set_result(goal_handle)
        return SimpleNamespace(server_is_ready=lambda: True, send_goal_async=lambda _g: send_fut)

    # Doorway at x=2.0, y=0.0, normal along +X (yaw=0.0); robot starts on negative side (x=0.0, side=-1)
    door_geom = {'x': 2.0, 'y': 0.0, 'yaw': 0.0, 'width_m': 1.0}

    def _reason_validator(pts):
        return None if path_stays_on_side(pts, door_geom, -1) else 'Rota cruza o vão não confirmado'

    # (a) Curved Nav2 path detouring past x=2.4 crosses doorway -> rejected by both str-reason and bool validators
    nav.planner = _make_planner([(0.0, 0.0), (2.45, 0.0), (0.6, 0.0)])
    cost_str, reason_str = nav.path_cost(0.6, 0.0, 0.0, expected_epoch=3, path_validator=_reason_validator)
    assert cost_str is None
    assert reason_str == 'Rota cruza o vão não confirmado'

    cost_bool, reason_bool = nav.path_cost(
        0.6, 0.0, 0.0, expected_epoch=3, path_validator=lambda pts: path_stays_on_side(pts, door_geom, -1)
    )
    assert cost_bool is None
    assert reason_bool == 'Rota rejeitada pelo validador'

    # (b) Safe corridor path staying strictly on side=-1 (x <= 0.6) -> accepted by both conventions
    nav.planner = _make_planner([(0.0, 0.0), (0.3, 0.0), (0.6, 0.0)])
    ok_cost_str, _ = nav.path_cost(0.6, 0.0, 0.0, expected_epoch=3, path_validator=_reason_validator)
    assert ok_cost_str == pytest.approx(0.6)

    ok_cost_bool, _ = nav.path_cost(
        0.6, 0.0, 0.0, expected_epoch=3, path_validator=lambda pts: path_stays_on_side(pts, door_geom, -1)
    )
    assert ok_cost_bool == pytest.approx(0.6)


def _floor_referenced_camera_tf(cam_x=0.0, cam_y=0.0, cam_z=1.60):
    """Build a level floor-referenced optical->map transform facing +X."""
    tf = np.eye(4, dtype=float)
    # Optical +Z -> map +X, optical +X -> map -Y, optical +Y -> map -Z (camera up = +Z)
    tf[:3, :3] = np.array([
        [0.0, 0.0, 1.0],
        [-1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
    ], dtype=float)
    tf[:3, 3] = [cam_x, cam_y, cam_z]
    return tf


def _depth_frame_for_world_box(k, tf, shape, x_range, y_range, z_range, bg_depth=6.0):
    """Synthesize a calibrated depth image observing a front face at x=x_range[0]."""
    h, w = shape
    depth = np.full((h, w), bg_depth, dtype=np.float32)
    inv_tf = np.linalg.inv(tf)
    ys = np.linspace(y_range[0], y_range[1], 48)
    zs = np.linspace(z_range[0], z_range[1], 48)
    yy, zz = np.meshgrid(ys, zs)
    xx = np.full_like(yy, float(x_range[0]))
    pts = np.column_stack((xx.ravel(), yy.ravel(), zz.ravel()))
    cam = (np.column_stack((pts, np.ones(len(pts)))) @ inv_tf.T)[:, :3]
    in_front = cam[:, 2] > 0.25
    cam = cam[in_front]
    pts = pts[in_front]
    px = cam @ k.T
    uv = px[:, :2] / px[:, 2, None]
    inside = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
    uv_i = np.floor(uv[inside]).astype(int)
    z_cam = cam[inside, 2].astype(np.float32)
    for (u_px, v_px), z_val in zip(uv_i, z_cam):
        if z_val < depth[v_px, u_px]:
            depth[v_px, u_px] = z_val
    bbox = [
        float(np.clip(uv[inside, 0].min() / w, 0.0, 1.0)),
        float(np.clip(uv[inside, 1].min() / h, 0.0, 1.0)),
        float(np.clip(uv[inside, 0].max() / w, 0.0, 1.0)),
        float(np.clip(uv[inside, 1].max() / h, 0.0, 1.0)),
    ]
    return depth, pts[inside], bbox


def test_elevation_filter_rejects_ceiling_beams_lintels_top_strips_and_floor_keeps_real_objects():
    from nara_detection_preview import (
        is_valid_object_elevation,
        proposal_has_valid_object_elevation,
    )

    tf = _floor_referenced_camera_tf(cam_z=1.60)
    # Wide-angle ZED-like intrinsics (~70 deg VFOV / ~110 deg HFOV at 320x240)
    k = np.array([[110.0, 0.0, 160.0], [0.0, 110.0, 120.0], [0.0, 0.0, 1.0]], dtype=float)
    shape = (240, 320)

    # Overhead ceiling beam at z in [2.61, 2.80], ~1.2 m forward on top-left strip
    depth_beam, pts_beam, bbox_beam = _depth_frame_for_world_box(
        k, tf, shape, (1.20, 1.30), (0.35, 0.85), (2.61, 2.80)
    )
    assert bbox_beam[1] <= 0.12
    assert is_valid_object_elevation(pts_beam, tf, bbox=bbox_beam) is False
    assert proposal_has_valid_object_elevation(bbox_beam, depth_beam, k, tf) is False

    # Door lintel z in [2.21, 2.45]
    lintel_pts = np.column_stack((np.full(40, 2.0), np.linspace(-0.4, 0.4, 40), np.linspace(2.21, 2.45, 40)))
    assert is_valid_object_elevation(lintel_pts, tf) is False

    # Flat dropped ceiling / soffit slab slightly below 2.15 m
    soffit_pts = np.column_stack((np.full(40, 2.0), np.linspace(-0.4, 0.4, 40), np.linspace(2.03, 2.08, 40)))
    assert is_valid_object_elevation(soffit_pts, tf) is False

    # Thin overhead strip pinned to top edge of camera image
    top_strip_pts = np.column_stack((np.full(40, 2.0), np.linspace(-0.4, 0.4, 40), np.linspace(2.02, 2.25, 40)))
    assert is_valid_object_elevation(top_strip_pts, tf, bbox=[0.05, 0.01, 0.35, 0.18]) is False

    # Flat floor tile / threshold reflection
    floor_pts = np.column_stack((np.full(40, 2.0), np.linspace(-0.4, 0.4, 40), np.linspace(0.0, 0.04, 40)))
    assert is_valid_object_elevation(floor_pts, tf) is False

    # Valid standing furniture (chair z in [0.15, 0.90]), plus border-clamped wide counter bbox
    depth_chair, pts_chair, bbox_chair = _depth_frame_for_world_box(
        k, tf, shape, (2.20, 2.40), (-0.25, 0.25), (0.15, 0.90)
    )
    assert is_valid_object_elevation(pts_chair, tf, bbox=bbox_chair) is True
    assert proposal_has_valid_object_elevation(bbox_chair, depth_chair, k, tf) is True
    depth_counter = np.full(shape, 6.0, dtype=np.float32)
    depth_counter[160:205, :] = 1.80  # solid counter across full width at z in [0.21, 0.95] m
    assert proposal_has_valid_object_elevation(
        [-0.001, 160 / 240.0, 1.001, 205 / 240.0], depth_counter, k, tf
    ) is True

    # Valid eye-level wall sign / whiteboard (z in [1.05, 1.95])
    depth_sign, pts_sign, bbox_sign = _depth_frame_for_world_box(
        k, tf, shape, (2.00, 2.05), (-0.30, 0.30), (1.05, 1.95)
    )
    assert is_valid_object_elevation(pts_sign, tf, bbox=bbox_sign) is True
    assert proposal_has_valid_object_elevation(bbox_sign, depth_sign, k, tf) is True

    # High vertical wall panel with real vertical height (z in [1.85, 2.15], span 0.30 m)
    wall_panel_pts = np.column_stack((np.full(40, 2.5), np.linspace(-0.3, 0.3, 40), np.linspace(1.85, 2.15, 40)))
    assert is_valid_object_elevation(wall_panel_pts, tf, bbox=[0.30, 0.15, 0.60, 0.40]) is True

    # Non-floor-referenced synthetic camera (np.eye(4)) bypasses gravity elevation filter
    assert is_valid_object_elevation(pts_beam, np.eye(4)) is True
    assert proposal_has_valid_object_elevation(bbox_beam, depth_beam, k, np.eye(4)) is True


def test_project_grounded_objects_suppresses_ceiling_and_floor_artifacts_keeps_furniture():
    from nara_detection_preview import project_grounded_objects

    tf = _floor_referenced_camera_tf(cam_z=1.60)
    k = np.array([[110.0, 0.0, 160.0], [0.0, 110.0, 120.0], [0.0, 0.0, 1.0]], dtype=float)
    shape = (240, 320)
    depth_beam, pts_beam, _ = _depth_frame_for_world_box(
        k, tf, shape, (1.20, 1.30), (0.35, 0.85), (2.62, 2.78)
    )
    depth_chair, pts_chair, _ = _depth_frame_for_world_box(
        k, tf, shape, (2.20, 2.40), (-0.25, 0.25), (0.25, 0.85)
    )
    depth = np.minimum(depth_beam, depth_chair)
    rgb = np.zeros((*shape, 3), dtype=np.uint8)
    packet = (rgb, depth, k, tf, 10.0, 100.0)

    ceiling_obj = {
        'id': 'object-ceiling',
        'label': 'painel informativo',
        'x': 1.25,
        'y': 0.60,
        'z': 2.70,
        'semantic_status': 'vlm_proposal',
        'instance_evidence': [{'points': pts_beam.tolist()}],
        'independent_evidence_ids': ['kf-1'],
    }
    chair_obj = {
        'id': 'object-chair',
        'label': 'cadeira',
        'x': 2.30,
        'y': 0.0,
        'z': 0.55,
        'semantic_status': 'multi_view_supported',
        'instance_evidence': [{'points': pts_chair.tolist()}],
        'independent_evidence_ids': ['kf-1', 'kf-2', 'kf-3'],
    }
    projected = project_grounded_objects(
        [ceiling_obj, chair_obj], packet, now=100.1, include_single_view=True
    )
    assert [o['id'] for o in projected] == ['object-chair']
    assert projected[0]['source'] == 'rgbd_multiview'


def test_record_detector_view_and_surface_snapshot_drop_ceiling_objects():
    from nara_detection_preview import record_detector_view
    from nara_rgbd_mapping import MappingService
    from nara_semantic_memory import SemanticMemory
    from nara_surface_mesh import SurfaceMesh

    tf = _floor_referenced_camera_tf(cam_z=1.60)
    k = np.array([[110.0, 0.0, 160.0], [0.0, 110.0, 120.0], [0.0, 0.0, 1.0]], dtype=float)
    shape = (240, 320)
    depth_beam, _, bbox_beam = _depth_frame_for_world_box(
        k, tf, shape, (1.20, 1.30), (0.35, 0.85), (2.62, 2.78)
    )
    depth_chair, _, bbox_chair = _depth_frame_for_world_box(
        k, tf, shape, (2.20, 2.40), (-0.25, 0.25), (0.20, 0.90)
    )
    depth = np.minimum(depth_beam, depth_chair)
    rgb = np.full((*shape, 3), 180, dtype=np.uint8)
    packet = (rgb, depth, k, tf, 12.0, 100.0)
    capture = {'frame_id': 'map', 'visit_id': 'v1', 'x': 0.0, 'y': 0.0, 'yaw': 0.0}

    memory = VisitMemory(None, 'map-elev')
    target_map = RGBDMap()
    detections = [
        {'label': 'painel informativo', 'confidence': 0.88, 'bbox': bbox_beam, 'model': 'yolo11n'},
        {'label': 'cadeira', 'confidence': 0.91, 'bbox': bbox_chair, 'model': 'yolo11n'},
    ]
    frame = record_detector_view(memory, target_map, packet, capture, detections, b'\xff\xd8\xff\xd9')
    assert frame is not None
    assert [p['label'] for p in frame['proposals']] == ['cadeira']

    # surface_snapshot(annotations=True) also drops ceiling/floor markers while keeping valid furniture & signs
    service = MappingService.__new__(MappingService)
    service.lock = threading.RLock()
    service.generation = 1
    service.surface = SurfaceMesh(stride=8)
    service.surface.add(rgb, depth, k, tf, 'map', 12.0)
    service.slam_poses = {}
    service.persistence_status = {'map_id': 'map-elev', 'localization': 'current_session'}
    service.map = RGBDMap()
    service.memory = SemanticMemory()
    service.map.objects = [
        {
            'id': 'obj-ceiling', 'label': 'painel', 'x': 1.2, 'y': 0.5, 'z': 2.71,
            'frame_id': 'map', 'semantic_status': 'vlm_proposal',
            'instance_evidence': [{'bounds_3d': [[1.1, 0.3, 2.62], [1.3, 0.8, 2.80]], 'points': [[1.2, 0.5, 2.7]]}],
        },
        {
            'id': 'obj-floor', 'label': 'tapete', 'x': 1.5, 'y': 0.0, 'z': 0.02,
            'frame_id': 'map', 'semantic_status': 'vlm_proposal',
            'instance_evidence': [{'bounds_3d': [[1.3, -0.2, 0.0], [1.7, 0.2, 0.03]], 'points': [[1.5, 0.0, 0.02]]}],
        },
        {
            'id': 'obj-chair', 'label': 'cadeira', 'x': 2.3, 'y': 0.0, 'z': 0.55,
            'frame_id': 'map', 'semantic_status': 'multi_view_supported',
            'instance_evidence': [{'bounds_3d': [[2.1, -0.2, 0.0], [2.5, 0.2, 0.85]], 'points': [[2.3, 0.0, 0.55]]}],
        },
        {
            'id': 'obj-sign', 'label': 'quadro', 'x': 2.0, 'y': 0.0, 'z': 1.50,
            'frame_id': 'map', 'semantic_status': 'vlm_proposal',
            'instance_evidence': [{'bounds_3d': [[1.95, -0.3, 1.10], [2.05, 0.3, 1.95]], 'points': [[2.0, 0.0, 1.50]]}],
        },
    ]
    view = service.surface_snapshot(annotations=True)
    assert [a['id'] for a in view['annotations']] == ['obj-chair', 'obj-sign']


def test_perception_detect_filters_ceiling_proposals_but_preserves_dynamic_person():
    from nara_rgbd_mapping import MappingService

    tf = _floor_referenced_camera_tf(cam_z=1.60)
    k = np.array([[110.0, 0.0, 160.0], [0.0, 110.0, 120.0], [0.0, 0.0, 1.0]], dtype=float)
    shape = (240, 320)
    depth_beam, _, bbox_beam = _depth_frame_for_world_box(
        k, tf, shape, (1.20, 1.30), (0.35, 0.85), (2.62, 2.78)
    )
    depth_chair, _, bbox_chair = _depth_frame_for_world_box(
        k, tf, shape, (2.20, 2.40), (-0.25, 0.25), (0.20, 0.90)
    )
    depth = np.minimum(depth_beam, depth_chair)
    rgb = np.zeros((*shape, 3), dtype=np.uint8)
    packet = (rgb, depth, k, tf, 15.0, 100.0)

    service = MappingService.__new__(MappingService)
    service.lock = threading.RLock()
    service.generation = 1
    service.suspended = False
    service.status = {}
    service._cached_cognitive_objects = None
    service.object_detector = SimpleNamespace(
        status={'state': 'ready', 'backend': 'stub'},
        detect=lambda _rgb: [
            {'label': 'painel', 'bbox': bbox_beam, 'score': 0.80, 'source': 'detector'},
            {'label': 'cadeira', 'bbox': bbox_chair, 'score': 0.85, 'source': 'detector'},
            {'label': 'pessoa', 'bbox': bbox_beam, 'score': 0.78, 'source': 'detector'},
        ],
    )
    service.object_preview_detector = SimpleNamespace(model=None, error=None)
    state = {
        'generation': 1,
        'packet': packet,
        'capture': {'x': 0.0, 'y': 0.0, 'yaw': 0.0},
    }
    out = service._perception_detect(state)
    labels = [p['label'] for p in out['detector_proposals']]
    assert 'painel' not in labels
    assert 'cadeira' in labels
    assert 'pessoa' in labels


def test_register_rgbd_returns_float32_depth_and_stamp_ring_holds_no_packet_refs():
    import gc
    import weakref
    from nara_rgbd_mapping import MappingService

    service = MappingService.__new__(MappingService)
    service.fixed_frame = 'map'
    service._packet_stamps_ns = deque(maxlen=8)
    tf_msg = SimpleNamespace(
        transform=SimpleNamespace(
            translation=SimpleNamespace(x=0.0, y=0.0, z=1.6),
            rotation=SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0),
        )
    )
    service.tf = SimpleNamespace(lookup_transform=lambda *args, **kwargs: tf_msg)

    rgb_src = np.full((16, 20, 3), 120, dtype=np.uint8)
    depth_f32_src = np.full((16, 20), 2.25, dtype=np.float32)
    depth_u16_src = np.full((16, 20), 1500, dtype=np.uint16)

    def _imgmsg_to_cv2(msg, encoding):
        return msg._arr

    service.bridge = SimpleNamespace(imgmsg_to_cv2=_imgmsg_to_cv2)

    def _msg(arr, enc, sec, nsec):
        from builtin_interfaces.msg import Time as RosTimeMsg
        return SimpleNamespace(
            _arr=arr,
            encoding=enc,
            header=SimpleNamespace(frame_id='cam_optical_frame', stamp=RosTimeMsg(sec=sec, nanosec=nsec)),
        )

    info = SimpleNamespace(
        height=16,
        width=20,
        k=[100.0, 0.0, 10.0, 0.0, 100.0, 8.0, 0.0, 0.0, 1.0],
        header=SimpleNamespace(frame_id='cam_optical_frame'),
    )

    pkt32, _ = service._register_rgbd(_msg(rgb_src, 'rgb8', 10, 123456789), _msg(depth_f32_src, '32FC1', 10, 123456789), info, 50.0)
    assert pkt32[1].dtype == np.float32
    assert np.allclose(pkt32[1], 2.25)
    # Detached copy: mutating source buffer must not mutate registered packet
    depth_f32_src[0, 0] = 9.99
    assert float(pkt32[1][0, 0]) == pytest.approx(2.25)
    assert service._stamp_ns_for_packet(pkt32) == 10_123_456_789

    pkt16, _ = service._register_rgbd(_msg(rgb_src, 'rgb8', 11, 987654321), _msg(depth_u16_src, '16UC1', 11, 987654321), info, 51.0)
    assert pkt16[1].dtype == np.float32
    assert np.allclose(pkt16[1], 1.5)
    assert service._stamp_ns_for_packet(pkt16) == 11_987_654_321

    # _packet_stamps_ns must NOT retain strong references to historical packets
    class _TrackedBuf:
        pass

    sentinel = _TrackedBuf()
    weak_ref = weakref.ref(sentinel)
    ephemeral_pkt = (sentinel, pkt32[1], pkt32[2], pkt32[3], 12.5, 52.0)
    service._record_packet_stamp_ns(ephemeral_pkt, 12_500_000_123)
    assert service._stamp_ns_for_packet(ephemeral_pkt) == 12_500_000_123
    del ephemeral_pkt, sentinel
    gc.collect()
    assert weak_ref() is None


def test_mapping_service_memory_bounds_compact_cloud_and_stale_jpeg_pruning(monkeypatch):
    from nara_rgbd_mapping import DEFAULT_MAX_VOXELS, MappingService, _default_max_voxels

    monkeypatch.delenv('NARA_MAX_VOXELS', raising=False)
    assert _default_max_voxels() == DEFAULT_MAX_VOXELS == 40000
    monkeypatch.setenv('NARA_MAX_VOXELS', '25000')
    assert _default_max_voxels() == 25000
    monkeypatch.setenv('NARA_MAX_VOXELS', 'invalid')
    assert _default_max_voxels() == 40000

    # Compact float32 (N, 6) optimized_cloud + ASCII PLY + rounded snapshot
    import struct
    from sensor_msgs_py import point_cloud2 as pc2_mod

    service = MappingService.__new__(MappingService)
    service.lock = threading.RLock()
    service.fixed_frame = 'map'
    service.map = RGBDMap()
    service.memory = VisitMemory(None, 'map-mem')
    service.events = SimpleNamespace(snapshot=lambda: {})
    service.status = {'sensor': 'ready'}
    service.visual_observation = None
    service.packet = None
    service.slam_poses = {}
    service.closed_doors = SimpleNamespace(snapshot=lambda _p: [])
    service.door_opening_evidence = {}
    service.persistence_status = {'map_id': 'map-mem', 'localization': 'current_session'}
    service.generation = 1
    service.node = SimpleNamespace(get_logger=lambda: SimpleNamespace(debug=lambda *_a: None))
    service.optimized_cloud = None
    service.cloud_received = 100.0

    packed_rgb = struct.unpack('f', struct.pack('I', (200 << 16) | (100 << 8) | 50))[0]
    raw_pts = np.array(
        [(1.23456, -0.5, 0.75, packed_rgb), (2.0, 0.25, 1.1, packed_rgb)],
        dtype=[('x', np.float32), ('y', np.float32), ('z', np.float32), ('rgb', np.float32)],
    )
    with patch.object(pc2_mod, 'read_points', return_value=raw_pts):
        service._convert_cloud(SimpleNamespace(width=2, height=1), np.eye(4, dtype=float), 1)
    cloud = service.optimized_cloud
    assert isinstance(cloud, np.ndarray)
    assert cloud.dtype == np.float32
    assert cloud.shape == (2, 6)

    ply = service.export_ply()
    assert 'element vertex 2' in ply
    assert '1.2346 -0.5000 0.7500 200 100 50' in ply

    snap = service.snapshot(limit=1)
    assert snap['geometry_source'] == 'rtabmap'
    assert isinstance(snap['points'], list) and len(snap['points']) == 1
    assert snap['points'][0][0] == pytest.approx(1.2346, abs=1e-4)

    # Stale detection_frames (> 3.5 s old) have their jpeg bytes cleared while fresh frames stay intact
    service.generation = 1
    service.suspended = False
    service.door_detector = SimpleNamespace(
        detect=lambda *a: [],
        visual_candidates=[],
        blocked_frames=(),
        model=None,
        profile='cv',
        error=None,
    )
    service.object_preview_detector = SimpleNamespace(model=None, detect=lambda _rgb: [], error=None)
    service.closed_doors = SimpleNamespace(
        add=lambda *a, **kw: None,
        track=lambda *a, **kw: None,
        projected_preview=lambda *a, **kw: [],
    )
    service._perception_worker_inflight = lambda: False
    service._fresh_cognitive_objects = lambda *a: None
    service._direct_motion_active = lambda: False
    service._perception_v2_fusion_enabled = lambda: False
    service._emit_room_transitions = lambda *a: None
    now_t = time.monotonic()
    stale_frame = {'received_at': now_t - 5.0, 'jpeg': b'old-jpeg-payload', 'doors': [], 'door_candidates': []}
    fresh_frame = {'received_at': now_t - 0.5, 'jpeg': b'fresh-jpeg-payload', 'doors': [], 'door_candidates': []}
    service.detection_frames = deque([stale_frame, fresh_frame], maxlen=12)
    service.detection_preview = fresh_frame
    rgb = np.zeros((32, 48, 3), dtype=np.uint8)
    depth = np.full((32, 48), 2.0, dtype=np.float32)
    k = np.array([[100.0, 0.0, 24.0], [0.0, 100.0, 16.0], [0.0, 0.0, 1.0]], dtype=float)
    packet = (rgb, depth, k, np.eye(4), 20.0, now_t)
    capture = {'frame_id': 'map', 'visit_id': 'v1', 'x': 0.0, 'y': 0.0, 'yaw': 0.0}
    service._detect_doors(packet, capture, service.memory, 1)
    assert 'error' not in service.status.get('door_detector', {})
    assert stale_frame['jpeg'] is None
    assert fresh_frame['jpeg'] == b'fresh-jpeg-payload'
    assert service.detection_preview['jpeg'] is not None


def _make_grid(width_m=10.0, height_m=10.0, res=0.05, origin=(-5.0, -5.0), fill=0):
    cols = int(round(width_m / res))
    rows = int(round(height_m / res))
    grid = np.full((rows, cols), fill, dtype=np.int16)
    meta = {'origin': [float(origin[0]), float(origin[1])], 'resolution': float(res)}
    return grid, meta


def _paint_rect(grid, meta, x0, x1, y0, y1, val=100):
    ox, oy = meta['origin']
    res = meta['resolution']
    ix0 = max(0, int(np.floor((x0 - ox) / res)))
    ix1 = min(grid.shape[1], int(np.ceil((x1 - ox) / res)))
    iy0 = max(0, int(np.floor((y0 - oy) / res)))
    iy1 = min(grid.shape[0], int(np.ceil((y1 - oy) / res)))
    grid[iy0:iy1, ix0:ix1] = val


def test_compute_frontal_inspection_pose_diverse_candidates_turn_clearance_and_fallbacks():
    from backend.agent.door_crossing import (
        choose_observed_approach,
        compute_corridor_advance_pose,
        compute_frontal_inspection_pose,
    )
    from nara_navigation import footprint_clearance
    from nara_safety import FOOTPRINT, SAFETY_MARGIN

    # Doorway at (0, 2.0) on North wall, normal along +Y (yaw = pi/2), robot in corridor at y < 2.0 (side = -1)
    portal = {'x': 0.0, 'y': 2.0, 'yaw': np.pi / 2.0, 'width_m': 1.2}
    robot_pose = (-3.0, 0.0, 0.0)

    # (a) Open corridor: #1 candidate is in [1.35, 1.65] and candidates[:6] are spatially diverse
    grid, meta = _make_grid(12.0, 12.0, res=0.05, origin=(-6.0, -6.0), fill=0)
    # Paint doorway wall left & right jambs at y in [1.95, 2.15]
    _paint_rect(grid, meta, -6.0, -0.60, 1.95, 2.15, 100)
    _paint_rect(grid, meta, 0.60, 6.0, 1.95, 2.15, 100)
    cands = compute_frontal_inspection_pose(portal, robot_pose, grid, meta, return_candidates=True)
    assert len(cands) >= 6
    first_standoff = 2.0 - cands[0][1]
    assert 1.35 <= first_standoff <= 1.65
    # Top-6 candidates must span multiple distinct standoffs/offsets (>= 0.14 m apart), not cluster at one point
    top6_dists = [
        np.hypot(cands[i][0] - cands[j][0], cands[i][1] - cands[j][1])
        for i in range(6) for j in range(i + 1, 6)
    ]
    assert min(top6_dists) >= 0.135

    # (b) Turn-clearance preference: pillar clips yaw=0 turn-in at (0, 0.50)
    # (y+0.54=1.04) while farther standoffs (y <= 0.35, y+0.54=0.89 < 0.92) stay turn-clear.
    grid_turn, meta_turn = _make_grid(12.0, 12.0, res=0.05, origin=(-6.0, -6.0), fill=0)
    _paint_rect(grid_turn, meta_turn, -6.0, -0.60, 1.95, 2.15, 100)
    _paint_rect(grid_turn, meta_turn, 0.60, 6.0, 1.95, 2.15, 100)
    _paint_rect(grid_turn, meta_turn, 0.70, 1.00, 0.92, 1.15, 100)
    pose_turn = compute_frontal_inspection_pose(portal, (-2.5, 0.50, 0.0), grid_turn, meta_turn)
    assert pose_turn is not None
    # Preferred pose avoids the pillar's yaw=0 turn-collision zone cleanly
    assert footprint_clearance(grid_turn, meta_turn['origin'], meta_turn['resolution'], *pose_turn, padding=SAFETY_MARGIN) == 'free'
    assert np.hypot(pose_turn[0] - 0.0, pose_turn[1] - 0.50) > 0.10
    # And when ALL Tier-0 poses clip a wide pillar on turn-in, a turn-clear Tier-1 centerline pose wins!
    grid_turn_t1, meta_turn_t1 = _make_grid(12.0, 12.0, res=0.05, origin=(-6.0, -6.0), fill=0)
    _paint_rect(grid_turn_t1, meta_turn_t1, -6.0, -0.60, 1.95, 2.15, 100)
    _paint_rect(grid_turn_t1, meta_turn_t1, 0.60, 6.0, 1.95, 2.15, 100)
    _paint_rect(grid_turn_t1, meta_turn_t1, 0.65, 0.95, 0.40, 0.70, 100)
    pose_turn_t1 = compute_frontal_inspection_pose(portal, (-2.5, 0.50, 0.0), grid_turn_t1, meta_turn_t1)
    assert pose_turn_t1 is not None
    assert (2.0 - pose_turn_t1[1]) >= 1.70
    assert footprint_clearance(grid_turn_t1, meta_turn_t1['origin'], meta_turn_t1['resolution'], *pose_turn_t1, padding=SAFETY_MARGIN) == 'free'

    # (c) Tier 1 centerline fallback (1.75..2.35 m) when [1.35, 1.65] front bumper hits flanking obstacles
    # Flanking furniture/wing walls at y in [1.40, 1.85], x in [0.25, 0.85] and [-0.85, -0.25]:
    # At d_n=1.65 (y=0.35), front bumper reaches 0.35+1.09=1.44 (hits y=1.40);
    # at d_n=1.75 (y=0.25), front bumper reaches 0.25+1.09=1.34 < 1.40 (clear!), sightline along x=0 clear!
    grid_far, meta_far = _make_grid(12.0, 12.0, res=0.05, origin=(-6.0, -6.0), fill=0)
    _paint_rect(grid_far, meta_far, -6.0, -0.60, 1.95, 2.15, 100)
    _paint_rect(grid_far, meta_far, 0.60, 6.0, 1.95, 2.15, 100)
    _paint_rect(grid_far, meta_far, 0.25, 0.85, 1.40, 1.85, 100)
    _paint_rect(grid_far, meta_far, -0.85, -0.25, 1.40, 1.85, 100)
    pose_far = compute_frontal_inspection_pose(portal, (0.0, -1.0, np.pi / 2.0), grid_far, meta_far)
    assert pose_far is not None
    far_standoff = 2.0 - pose_far[1]
    assert 1.70 <= far_standoff <= 2.36
    assert footprint_clearance(grid_far, meta_far['origin'], meta_far['resolution'], *pose_far, padding=SAFETY_MARGIN) == 'free'

    # (d) Tier 2 narrow-hallway fallback (1.22..1.30 m) when opposite corridor wall blocks >= 1.35 m
    # Doorway at y=2.0; opposite South wall at y=0.32 -> hallway clear width = 1.63 m.
    # At d_n=1.35 (y=0.65), rear extends to 0.65 - 0.21 - 0.12 = 0.32 (hits wall).
    # At d_n=1.22 (y=0.78), rear is at 0.45 (clear!), front bumper is at 0.78 + 0.97 + 0.12 = 1.87 (< 2.0 by 13 cm!).
    grid_narrow, meta_narrow = _make_grid(12.0, 12.0, res=0.05, origin=(-6.0, -6.0), fill=0)
    _paint_rect(grid_narrow, meta_narrow, -6.0, -0.60, 1.95, 2.15, 100)
    _paint_rect(grid_narrow, meta_narrow, 0.60, 6.0, 1.95, 2.15, 100)
    _paint_rect(grid_narrow, meta_narrow, -6.0, 6.0, -6.0, 0.35, 100)
    pose_narrow = compute_frontal_inspection_pose(portal, (-2.0, 1.0, 0.0), grid_narrow, meta_narrow)
    assert pose_narrow is not None
    narrow_standoff = 2.0 - pose_narrow[1]
    bumper_min_safe = max(abs(FOOTPRINT[0]), abs(FOOTPRINT[1])) + SAFETY_MARGIN + 0.12
    assert bumper_min_safe - 1e-6 <= narrow_standoff < 1.35
    assert footprint_clearance(grid_narrow, meta_narrow['origin'], meta_narrow['resolution'], *pose_narrow, padding=SAFETY_MARGIN) == 'free'

    # choose_observed_approach also succeeds cleanly in the same narrow hallway without relaxing padding
    approach_narrow = choose_observed_approach(portal, (-2.0, 1.0, 0.0), grid_narrow, meta_narrow)
    assert approach_narrow is not None
    assert footprint_clearance(grid_narrow, meta_narrow['origin'], meta_narrow['resolution'], *approach_narrow, padding=SAFETY_MARGIN) == 'free'
    assert (2.0 - approach_narrow[1]) >= bumper_min_safe - 1e-6

    # (e) Strict fail-closed when hallway is too tight (< 1.50 m clear depth) or unknown (-1)
    grid_too_tight, meta_too_tight = _make_grid(12.0, 12.0, res=0.05, origin=(-6.0, -6.0), fill=0)
    _paint_rect(grid_too_tight, meta_too_tight, -6.0, -0.60, 1.95, 2.15, 100)
    _paint_rect(grid_too_tight, meta_too_tight, 0.60, 6.0, 1.95, 2.15, 100)
    _paint_rect(grid_too_tight, meta_too_tight, -6.0, 6.0, -6.0, 0.55, 100)
    assert compute_frontal_inspection_pose(portal, (-2.0, 1.1, 0.0), grid_too_tight, meta_too_tight) is None
    assert choose_observed_approach(portal, (-2.0, 1.1, 0.0), grid_too_tight, meta_too_tight) is None

    grid_unk, meta_unk = _make_grid(12.0, 12.0, res=0.05, origin=(-6.0, -6.0), fill=-1)
    assert compute_frontal_inspection_pose(portal, robot_pose, grid_unk, meta_unk) is None

    # (f) compute_corridor_advance_pose routes laterally past a corridor box obstacle
    grid_adv, meta_adv = _make_grid(16.0, 12.0, res=0.05, origin=(-8.0, -6.0), fill=0)
    _paint_rect(grid_adv, meta_adv, -2.5, -1.5, -0.25, 0.25, 100)  # centerline obstacle
    portal_x = {'x': 4.0, 'y': 0.0, 'yaw': 0.0, 'width_m': 1.2}
    adv_cands = compute_corridor_advance_pose(portal_x, (-5.0, 0.0, 0.0), grid_adv, meta_adv, return_candidates=True)
    assert len(adv_cands) >= 2
    assert all(
        footprint_clearance(grid_adv, meta_adv['origin'], meta_adv['resolution'], *p, padding=SAFETY_MARGIN) == 'free'
        for p in adv_cands
    )


def test_choose_observed_exit_asymmetric_centered_lane_and_aperture_midpoint():
    from backend.agent.door_crossing import choose_observed_exit
    from nara_navigation import footprint_clearance
    from nara_safety import FOOTPRINT, SAFETY_MARGIN

    # Doorway at (0, 0), normal along +X (yaw = 0.0), robot on side = -1 facing +X.
    # Wheelchair lateral footprint is asymmetric: ymin=-0.33, ymax=+0.42 (width 0.75 m).
    # With padding=0.12 and 2 cm arrival tolerance, total required lateral span = 0.75 + 0.24 + 0.04 = 1.03 m.
    # On a 1.05 m doorway, offset=0.0 violates left clearance (0.42+0.12+0.02=0.56 > 0.525),
    # whereas the exact centered asymmetric lane at offset = -0.045 m fits cleanly!
    grid, meta = _make_grid(10.0, 10.0, res=0.02, origin=(-5.0, -5.0), fill=0)
    # Paint doorway jambs at x in [-0.04, 0.04], leaving exact 1.05 m opening y in [-0.525, +0.525]
    _paint_rect(grid, meta, -0.04, 0.04, 0.54, 5.0, 100)
    _paint_rect(grid, meta, -0.04, 0.04, -5.0, -0.54, 100)

    portal_105 = {'x': 0.0, 'y': 0.0, 'yaw': 0.0, 'width_m': 1.05}
    robot_pose = (-1.5, -0.045, 0.0)
    goal = choose_observed_exit(portal_105, -1, grid, meta, robot_pose=robot_pose, padding=SAFETY_MARGIN)
    assert goal is not None
    assert goal[0] >= 0.37
    # Centered lane shifts by -0.045 m (compensating left joystick asymmetry)
    assert goal[1] == pytest.approx(-0.045, abs=0.015)
    assert footprint_clearance(grid, meta['origin'], meta['resolution'], *goal, padding=SAFETY_MARGIN) == 'free'

    # Also works with a tight aperture_intervals sub-opening shifted off-center
    portal_wide = {'x': 0.0, 'y': 0.0, 'yaw': 0.0, 'width_m': 1.80}
    grid_open, meta_open = _make_grid(10.0, 10.0, res=0.02, origin=(-5.0, -5.0), fill=0)
    goal_iv = choose_observed_exit(
        portal_wide, -1, grid_open, meta_open,
        robot_pose=(-1.5, 0.20, 0.0),
        padding=SAFETY_MARGIN,
        aperture_intervals=[(-0.30, 0.74)],  # 1.04 m clear interval -> unique centered lane near +0.175
    )
    assert goal_iv is not None
    assert goal_iv[1] == pytest.approx(0.175, abs=0.015)

    # Strictly fail-closed when doorway width < 1.03 m under SAFETY_MARGIN = 0.12
    portal_too_narrow = {'x': 0.0, 'y': 0.0, 'yaw': 0.0, 'width_m': 1.00}
    assert choose_observed_exit(portal_too_narrow, -1, grid_open, meta_open, robot_pose=(-1.5, 0.0, 0.0), padding=SAFETY_MARGIN) is None


def test_auto_frontal_door_inspection_unblocks_verifying_doorway_and_respects_fail_closed(monkeypatch):
    from nara_perception_events import PerceptionEvents
    from nara_rgbd_mapping import MappingService

    monkeypatch.setenv('NARA_AI_ENABLED', '1')
    now_t = time.monotonic()
    tf = _floor_referenced_camera_tf(cam_x=0.0, cam_y=0.0, cam_z=1.34)
    k = np.array([[220.0, 0.0, 160.0], [0.0, 220.0, 120.0], [0.0, 0.0, 1.0]], dtype=float)
    rgb = np.zeros((240, 320, 3), dtype=np.uint8)
    depth = np.full((240, 320), 4.0, dtype=np.float32)
    packet = (rgb, depth, k, tf, 50.0, now_t)

    def _make_service(door_entry, *, nav_status='idle', opening_ev=None):
        service = MappingService.__new__(MappingService)
        service.lock = threading.RLock()
        service.generation = 1
        service.fixed_frame = 'map'
        service.suspended = False
        service.future = None
        service.vlm_retry_after = 0.0
        service._vlm_retry_source = None
        service.handle_observation = None
        service.handle_session_until = 0.0
        service.handle_session_generation = 0
        service.door_inspections = {}
        service.door_opening_evidence = dict(opening_ev or {})
        service.slam_poses = {}
        service.persistence_status = {'map_id': 'map-r2', 'localization': 'current_session'}
        service.store = SimpleNamespace(manifest={'map_id': 'map-r2'})
        service.closed_doors = SimpleNamespace(snapshot=lambda _p: [])
        service.events = PerceptionEvents()
        service.memory = VisitMemory(None, 'map-r2')
        service.memory.latest_pose = (0.0, 0.0, 0.0)
        service.packet = packet
        preview = {
            'received_at': now_t,
            'capture_pose': [0.0, 0.0, 0.0],
            'doors': [door_entry],
            'door_candidates': [],
        }
        service.detection_preview = preview
        service.detection_frames = deque([preview], maxlen=12)
        service.node = SimpleNamespace(
            navigation=SimpleNamespace(lock=threading.RLock(), events=[], status=nav_status)
        )
        service._direct_motion_active = lambda: False
        service._schedule_handle_observation = lambda: None
        service._schedule_room_entry = lambda: None
        calls = []
        service.request_door_inspection = lambda door_id, **kw: (
            calls.append((door_id, kw)) or {'accepted': True, 'status': 'queued'}
        )
        return service, calls

    open_unverified = {
        'id': 'portal-4', 'x': 1.85, 'y': 0.0, 'yaw': 0.0, 'width_m': 1.61,
        'frame_id': 'map', 'bbox': [0.28, 0.15, 0.72, 0.90],
        'state': 'unknown', 'blocking_surface_measured': False,
    }
    svc, calls = _make_service(open_unverified)
    svc._dispatch_perception_event()
    assert len(calls) == 1
    assert calls[0][0] == 'portal-4'
    assert calls[0][1]['reason'] == 'auto_frontal_standoff'
    # Per-door cooldown prevents spamming Ollama on immediate next tick
    svc._dispatch_perception_event()
    assert len(calls) == 1

    # Skips while navigation is actively moving
    svc_moving, calls_moving = _make_service(open_unverified, nav_status='navigating')
    svc_moving._dispatch_perception_event()
    assert calls_moving == []

    # Skips when door already has fresh open_confirmed evidence
    svc_open, calls_open = _make_service(
        open_unverified,
        opening_ev={
            'portal-4': {
                'source': 'frontal_rgbd_vlm', 'leaf_state': 'open', 'status': 'open_confirmed',
                'blocking_surface_measured': False, 'recorded_monotonic': now_t,
                'generation': 1, 'frame_id': 'map', 'map_id': 'map-r2',
            }
        },
    )
    svc_open._dispatch_perception_event()
    assert calls_open == []

    # Fail-closed: skips blocking/closed doors (remains closed_or_glass)
    closed_door = {**open_unverified, 'id': 'portal-2', 'blocking_surface_measured': True}
    svc_closed, calls_closed = _make_service(closed_door)
    svc_closed._dispatch_perception_event()
    assert calls_closed == []


def test_cross_corridor_false_batente_and_ramp_railing_rejected_by_3d_geometry():
    from nara_closed_doors import surface_support
    from nara_door_vision import (
        DoorVisionDetector,
        _frame_has_3d_header_or_flanks,
        _proposal_disproved_by_far_depth,
    )
    from nara_place_geometry import visual_door_geometry

    tf = _floor_referenced_camera_tf(cam_x=0.0, cam_y=0.0, cam_z=1.34)
    k = np.array([[200.0, 0.0, 160.0], [0.0, 200.0, 120.0], [0.0, 0.0, 1.0]], dtype=float)
    h, w = 240, 320

    # (a) Cross-corridor false Batente: left corridor wall at y=+1.4 m and right corridor wall at y=-1.4 m
    # at x=6.0 m (2.8 m span <= 3.2 m), empty corridor air (depth 18 m) between them and floating ceiling
    # light beam at x=3.5 m (2.5 m off-plane!), with perpendicular corridor walls outside both jambs.
    depth_corr = np.full((h, w), 18.0, dtype=np.float32)
    # Paint corridor side walls tapering from x=3.0 at image edges to x=6.0 at u=113 and u=207
    for u_px in range(0, 114):
        depth_corr[50:220, u_px] = np.float32(3.0 + 3.0 * (u_px / 113.0))
    for u_px in range(207, w):
        depth_corr[50:220, u_px] = np.float32(6.0 - 3.0 * ((u_px - 207) / max(1, w - 208)))
    # Floating ceiling light beam 2.5 m in front of jamb plane
    depth_corr[42:52, 95:225] = 3.5
    fake_geom = {
        'x': 6.0, 'y': 0.0, 'z': 1.1, 'yaw': 0.0, 'width_m': 2.8,
        'jambs': [[6.0, 1.4, 1.1], [6.0, -1.4, 1.1]],
        'frame_outline_3d': [[6.0, 1.4, 0.0], [6.0, 1.4, 2.2], [6.0, -1.4, 2.2], [6.0, -1.4, 0.0]],
    }
    fake_bbox = [113 / w, 50 / h, 207 / w, 220 / h]
    assert _frame_has_3d_header_or_flanks(depth_corr, k, tf, fake_geom, fake_bbox) is False

    # (b) Far-depth (> 8.5 m) cross-corridor pair with 3.8 m corridor width is disproved by far depth
    depth_far = np.full((h, w), 18.0, dtype=np.float32)
    # At x=10 m, y=+-1.9 m projects to u = 160 -/+ 200*(1.9/10) = 122 and 198
    depth_far[60:210, 116:128] = 10.0
    depth_far[60:210, 192:204] = 10.0
    far_prop = {'bbox': [122 / w, 60 / h, 198 / w, 210 / h], 'source': 'opencv_rgbd_edges', 'component': 'door_frame'}
    assert _proposal_disproved_by_far_depth(far_prop, depth_far, k, tf, max_width_m=3.2) is True

    # (c) Real doorway at x=4.0 m with solid coplanar wall header above opening PASSES
    depth_real = np.full((h, w), 9.0, dtype=np.float32)
    # Wall at x=4.0 m around opening (width 1.4 m -> u in [125, 195], height 2.15 m -> v in [80, 187])
    depth_real[40:200, 90:126] = 4.0
    depth_real[40:200, 194:230] = 4.0
    depth_real[40:82, 125:195] = 4.0  # coplanar lintel header!
    real_geom = {
        'x': 4.0, 'y': 0.0, 'z': 1.07, 'yaw': 0.0, 'width_m': 1.4,
        'jambs': [[4.0, 0.7, 1.07], [4.0, -0.7, 1.07]],
        'frame_outline_3d': [[4.0, 0.7, 0.0], [4.0, 0.7, 2.15], [4.0, -0.7, 2.15], [4.0, -0.7, 0.0]],
    }
    assert _frame_has_3d_header_or_flanks(depth_real, k, tf, real_geom, [125 / w, 80 / h, 195 / w, 187 / h]) is True

    # (d) Waist-high ramp railing posts (z_top ~ 1.15 m < 1.55 m) rejected by visual_door_geometry
    depth_rail = np.full((h, w), 8.0, dtype=np.float32)
    # Railing posts at x=3.0 m, z in [0.10, 1.15] -> v_top = 120 + 200*(1.34-1.15)/3 = 133, v_bot = 203
    depth_rail[133:203, 115:125] = 3.0
    depth_rail[133:203, 195:205] = 3.0
    rail_prop = {'bbox': [120 / w, 133 / h, 200 / w, 203 / h], 'width_basis': 'clear_aperture'}
    assert visual_door_geometry(rail_prop, depth_rail, k, tf) is None

    # (e) Waist-high ramp guardrail panel (z in [0.15, 1.15]) rejected by closed-door surface_support,
    # while a full-height closed door leaf (z in [0.05, 2.10]) passes!
    depth_guard = np.full((h, w), 8.0, dtype=np.float32)
    depth_guard[133:200, 105:215] = 3.0
    assert surface_support(depth_guard, k, tf, [105 / w, 133 / h, 215 / w, 200 / h]) is None

    depth_leaf = np.full((h, w), 8.0, dtype=np.float32)
    # Real door leaf at x=3.0 m, z in [0.05, 2.10] -> v_top = 120 - 200*(2.10-1.34)/3 = 69, v_bot = 206
    depth_leaf[69:206, 110:210] = 3.0
    leaf_sup = surface_support(depth_leaf, k, tf, [110 / w, 69 / h, 210 / w, 206 / h])
    assert leaf_sup is not None
    assert leaf_sup['surface_height_m'] >= 1.5


def test_closed_door_deduplicates_same_wide_glass_leaf_and_projected_preview():
    from nara_closed_doors import ClosedDoorObservations

    tf = _floor_referenced_camera_tf(cam_x=0.0, cam_y=0.0, cam_z=1.34)
    k = np.array([[160.0, 0.0, 160.0], [0.0, 160.0, 120.0], [0.0, 0.0, 1.0]], dtype=float)
    rgb = np.zeros((240, 320, 3), dtype=np.uint8)
    depth = np.full((240, 320), 2.5, dtype=np.float32)
    packet1 = (rgb, depth, k, tf, 10.0, 100.0)
    packet2 = (rgb, depth, k, tf, 11.0, 101.0)
    capture = {'x': 0.0, 'y': 0.0, 'yaw': 0.0, 'frame_id': 'map'}

    store = ClosedDoorObservations(clock=lambda: 102.0)
    # Two overlapping detections shifted along the SAME 1.60 m wide glass door (left half vs right half)
    store.add(
        [{'bbox': [0.12, 0.10, 0.68, 0.90], 'state': 'unknown'}],
        packet1, capture, None, geometry_only=True,
    )
    store.add(
        [{'bbox': [0.32, 0.10, 0.88, 0.90], 'state': 'closed', 'kind': 'glass_sliding'}],
        packet2, capture, 'kf-2', geometry_only=False,
    )
    snap = store.snapshot()
    assert len(snap) == 1
    assert snap[0]['kind'] == 'glass_sliding'
    assert snap[0]['state'] == 'closed_hypothesis'

    # Even if two distinct entries somehow project overlapping 2D boxes, projected_preview deduplicates
    dup_entry = dict(store.entries[0])
    dup_entry['id'] = 'closed-door-dup-geom'
    dup_entry['source'] = 'rgbd_blocking_surface'
    dup_entry['state'] = 'unknown_hypothesis'
    dup_entry['kind'] = 'unknown'
    store.entries.append(dup_entry)
    previews = store.projected_preview(packet2, capture, localized=True)
    assert len(previews) == 1
    assert previews[0]['id'] == snap[0]['id']


def test_self_footrest_wheelchair_body_and_floor_patch_rejected_by_elevation_guard():
    from nara_detection_preview import (
        is_valid_object_elevation,
        proposal_has_valid_object_elevation,
    )

    tf = _floor_referenced_camera_tf(cam_x=0.0, cam_y=0.0, cam_z=1.34)
    k = np.array([[110.0, 0.0, 160.0], [0.0, 110.0, 120.0], [0.0, 0.0, 1.0]], dtype=float)
    shape = (240, 320)

    # Close low footrest (range < 0.75 m, z < 0.35 m)
    footrest_pts = np.column_stack((np.full(30, 0.62), np.linspace(-0.22, 0.22, 30), np.linspace(0.14, 0.28, 30)))
    assert is_valid_object_elevation(footrest_pts, tf) is False

    # Bottom-pinned wheelchair footrest/joystick inside wheelchair footprint (fwd=0.85 m, lat=-0.10 m, z<=0.65)
    body_pts = np.column_stack((np.full(30, 0.85), np.linspace(-0.25, 0.05, 30), np.linspace(0.20, 0.65, 30)))
    assert is_valid_object_elevation(body_pts, tf, bbox=[0.28, 0.74, 0.56, 0.99]) is False

    # Floor-dominated blue ramp strip patch (median z <= 0.08, p90 <= 0.25)
    floor_ramp_z = np.concatenate((np.full(24, 0.02), np.linspace(0.05, 0.22, 8)))
    floor_ramp_pts = np.column_stack((np.full(32, 2.4), np.linspace(-0.5, 0.5, 32), floor_ramp_z))
    assert is_valid_object_elevation(floor_ramp_pts, tf) is False

    # External chair at 1.35 m forward, z in [0.15, 0.90] still passes cleanly
    depth_chair, pts_chair, bbox_chair = _depth_frame_for_world_box(
        k, tf, shape, (1.35, 1.50), (-0.25, 0.25), (0.15, 0.90)
    )
    assert is_valid_object_elevation(pts_chair, tf, bbox=bbox_chair) is True
    assert proposal_has_valid_object_elevation(bbox_chair, depth_chair, k, tf) is True


def test_annotate_staggers_overlapping_door_and_leaf_hud_labels():
    from nara_detection_preview import _place_label_rect, annotate

    placed = []
    w, h = 640, 480
    # Two adjacent door banners at the same y + an overlapping glass leaf banner right beneath
    r1 = _place_label_rect(210, 180, 260, 12, placed, w, h)
    r2 = _place_label_rect(320, 180, 260, 12, placed, w, h)
    r3 = _place_label_rect(225, 184, 240, 12, placed, w, h)
    assert len(placed) == 3
    for i in range(len(placed)):
        x0, y0, x1, y1 = placed[i]
        assert 0 <= x0 < x1 <= w
        assert 2 <= y0 < y1 <= h - 28
        for j in range(i + 1, len(placed)):
            bx0, by0, bx1, by1 = placed[j]
            ix = min(x1, bx1) - max(x0, bx0)
            iy = min(y1, by1) - max(y0, by0)
            assert not (ix > 0 and iy > 0), f'Overlapping HUD banners: {placed[i]} vs {placed[j]}'
    assert r1[1] != r2[1]

    # End-to-end annotate() smoke test with overlapping door frame + glass leaf + adjacent door
    rgb = np.full((h, w, 3), 180, dtype=np.uint8)
    doors = [
        {'width_m': 1.60, 'bbox': [0.30, 0.35, 0.55, 0.85], 'opening_status': 'closed_or_glass'},
        {'width_m': 1.65, 'bbox': [0.52, 0.35, 0.78, 0.85], 'opening_status': 'open_confirmed'},
    ]
    cands = [
        {'measurement_state': 'unconfirmed', 'component': 'door_leaf', 'bbox': [0.32, 0.36, 0.53, 0.84], 'opening_status': 'closed_or_glass'},
    ]
    jpeg = annotate(rgb, doors, [], 123.45, cands)
    assert jpeg is not None and jpeg[:2] == b'\xff\xd8'


def test_open_confirmed_hud_matches_grounding_gate_confirm_real_sensor_opening():
    from backend.agent.context import confirm_real_sensor_opening, current_door_observations
    from nara_detection_preview import classify_door_opening_status

    now = time.monotonic()
    # Exact Room 104 r2_04 Row 75 geometry with calibrated ZED 2i 640x480 110-deg intrinsics:
    # portal-3 at (1.071, -2.362), normal along +Y (yaw = pi/2), width = 1.604 m.
    # base pose = (0.093, -1.451, yaw = -0.843) -> base standoff = 0.91 m, dist = 1.34 m, inc = 47.0 deg.
    # camera offset -0.41 m behind base_link -> cam range = 1.75 m, cam standoff = 1.22 m, cam inc = 45.8 deg.
    portal = {
        'id': 'portal-3', 'x': 1.071, 'y': -2.362, 'yaw': np.pi / 2.0, 'width_m': 1.604,
        'frame_id': 'map', 'tracking_status': 'confirmed',
        'frame_outline_3d': [
            [0.269, -2.362, 0.0], [0.269, -2.362, 2.1],
            [1.873, -2.362, 2.1], [1.873, -2.362, 0.0],
        ],
    }
    pose = [0.093, -1.451, -0.843]
    cam_x = pose[0] - 0.41 * float(np.cos(pose[2]))
    cam_y = pose[1] - 0.41 * float(np.sin(pose[2]))
    fwd = np.array([float(np.cos(pose[2])), float(np.sin(pose[2])), 0.0], dtype=float)
    up = np.array([0.0, 0.0, 1.0], dtype=float)
    right = np.cross(fwd, up)
    tf = np.eye(4, dtype=float)
    tf[:3, 0] = right
    tf[:3, 1] = -up
    tf[:3, 2] = fwd
    tf[:3, 3] = [cam_x, cam_y, 1.34]
    k = np.array([[224.07, 0.0, 320.0], [0.0, 224.07, 240.0], [0.0, 0.0, 1.0]], dtype=float)
    rgb = np.zeros((480, 640, 3), dtype=np.uint8)
    # Raycast a real physical wall at y = -2.362 with a 1.604 m open doorway at x in [0.269, 1.873], z in [0, 2.1],
    # and an open room interior 5.0 m deep behind the doorway.
    u_grid, v_grid = np.meshgrid(np.arange(640, dtype=np.float32), np.arange(480, dtype=np.float32))
    rays_cam = np.stack([(u_grid - 320.0) / 224.07, (v_grid - 240.0) / 224.07, np.ones_like(u_grid)], axis=-1)
    rays_map = rays_cam @ tf[:3, :3].T
    depth = np.full((480, 640), 5.0, dtype=np.float32)
    valid_y = rays_map[..., 1] < -1e-4
    t_wall = np.where(valid_y, (-2.362 - cam_y) / np.where(valid_y, rays_map[..., 1], -1.0), 1e6)
    hit_x = cam_x + t_wall * rays_map[..., 0]
    hit_z = 1.34 + t_wall * rays_map[..., 2]
    in_opening = (hit_x > 0.269) & (hit_x < 1.873) & (hit_z >= 0.0) & (hit_z <= 2.1)
    on_wall = valid_y & (t_wall > 0.25) & (t_wall < 5.0) & (~in_opening)
    depth[on_wall] = t_wall[on_wall].astype(np.float32)
    packet = (rgb, depth, k, tf, 100.0, now - 0.1)

    open_ev = {
        'source': 'frontal_rgbd_vlm', 'door_id': 'portal-3',
        'frame_id': 'map', 'map_id': 'map-r3', 'generation': 1,
        'received_at': now - 2.0, 'recorded_monotonic': now - 2.0,
        'camera_range_m': 1.745, 'distance_m': 1.745, 'standoff_m': 1.217, 'incidence_deg': 45.78,
        'candidate': 'door', 'leaf_state': 'open', 'state': 'open', 'visual_state': 'open',
        'passage_class': 'open_passage', 'status': 'open_confirmed',
        'blocking_surface_measured': False, 'glass_cues_visible': False,
        'floor_continues_unbroken': True, 'interior_clearly_visible': True,
        'open_visual_confirmed': True, 'portal_confirmed': True,
    }
    snapshot = {
        'frame_id': 'map', 'sensor_age_s': 0.1,
        'persistence': {'map_id': 'map-r3', 'localization': 'slam_live'},
        'semantic_memory': {'last_visit_pose': pose, 'portals': [portal]},
        'closed_doors': [],
        'door_opening_evidence': {'portal-3': open_ev},
    }
    # Even when ONLY door_opening_evidence is populated (no frontal_door_verdicts alias),
    # HUD, confirm_real_sensor_opening, and current_door_observations MUST all agree!
    preview_frame = {
        'received_at': now - 0.1,
        'capture_pose': list(pose),
        'doors': [{**portal, 'bbox': [0.245, 0.164, 0.662, 1.0], 'source': 'opencv_rgbd_edges'}],
        'door_candidates': [],
    }
    mapping = SimpleNamespace(
        lock=threading.RLock(), fixed_frame='map', suspended=False, generation=1,
        store=SimpleNamespace(manifest={'map_id': 'map-r3'}),
        memory=SimpleNamespace(lock=threading.RLock(), latest_pose=pose, portals=[portal]),
        detection_preview=preview_frame,
        detection_frames=[preview_frame],
        slam_poses={},
        packet=packet, node=None,
        door_opening_evidence={'portal-3': open_ev},
        get_opening_evidence=lambda d, now=None: open_ev if (isinstance(d, dict) and d.get('id') == 'portal-3') else None,
    )
    hud_status = classify_door_opening_status(portal, packet=packet, now=now, opening_evidence=open_ev)
    assert hud_status == 'open_confirmed'

    verdict = confirm_real_sensor_opening(mapping, snapshot, portal, packet=packet, now=now)
    assert verdict['confirmed'] is True
    assert verdict['state'] == 'open_measured'

    # End-to-end current_door_observations() must also expose state='open_measured' + opening_confirmed=True!
    obs = current_door_observations(mapping, snapshot)
    assert len(obs) == 1
    assert obs[0]['id'] == 'portal-3'
    assert obs[0]['state'] == 'open_measured'
    assert obs[0]['opening_confirmed'] is True

    # Aligned 20 s TTL: at age 22 s, BOTH HUD and confirm_real_sensor_opening expire fail-closed!
    stale_ev = {**open_ev, 'received_at': now - 22.0, 'recorded_monotonic': now - 22.0}
    mapping.door_opening_evidence = {'portal-3': stale_ev}
    snapshot['door_opening_evidence'] = {'portal-3': stale_ev}
    assert classify_door_opening_status(portal, packet=packet, now=now, opening_evidence=stale_ev) != 'open_confirmed'
    assert confirm_real_sensor_opening(mapping, snapshot, portal, packet=packet, now=now)['confirmed'] is False

    # Oblique at far range (dist 2.3 m, incidence 42.6 deg) stays strictly fail-closed on BOTH HUD and gate!
    mapping.door_opening_evidence = {'portal-3': open_ev}
    snapshot['door_opening_evidence'] = {'portal-3': open_ev}
    far_pose = [-0.50, -0.65, -0.82]
    far_tf = tf.copy()
    far_tf[:3, 3] = [far_pose[0] - 0.41 * float(np.cos(far_pose[2])), far_pose[1] - 0.41 * float(np.sin(far_pose[2])), 1.34]
    far_packet = (rgb, depth, k, far_tf, 100.0, now - 0.1)
    far_oblique_snap = {**snapshot, 'semantic_memory': {'last_visit_pose': far_pose, 'portals': [portal]}}
    assert classify_door_opening_status(portal, packet=far_packet, now=now, opening_evidence=open_ev) != 'open_confirmed'
    assert confirm_real_sensor_opening(mapping, far_oblique_snap, portal, packet=far_packet, now=now)['confirmed'] is False


def test_vlm_vram_eviction_guards_cooldown_chat_grace_and_short_keep_alive(monkeypatch):
    from nara_perception_events import PerceptionEvents
    from nara_rgbd_mapping import (
        DEFAULT_AUTO_FRONTAL_DOOR_COOLDOWN_S,
        DEFAULT_VLM_KEEP_ALIVE,
        MappingService,
        _auto_frontal_door_cooldown_s,
        _ollama_keep_alive,
        _vlm_keep_alive,
    )

    monkeypatch.delenv('NARA_VLM_KEEP_ALIVE', raising=False)
    monkeypatch.delenv('NARA_OLLAMA_VLM_KEEP_ALIVE', raising=False)
    monkeypatch.delenv('NARA_OLLAMA_KEEP_ALIVE', raising=False)
    monkeypatch.delenv('NARA_AUTO_FRONTAL_DOOR_COOLDOWN_S', raising=False)
    assert _vlm_keep_alive() == DEFAULT_VLM_KEEP_ALIVE == '15m'
    assert _ollama_keep_alive() == '5m'
    assert _auto_frontal_door_cooldown_s() == DEFAULT_AUTO_FRONTAL_DOOR_COOLDOWN_S == 25.0
    monkeypatch.setenv('NARA_OLLAMA_VLM_KEEP_ALIVE', '20s')
    assert _vlm_keep_alive() == '20s'
    monkeypatch.setenv('NARA_VLM_KEEP_ALIVE', '30m')
    assert _vlm_keep_alive() == '30m'

    # Chat-active grace window defers auto-frontal VLM inspection so qwen3.5:2b never evicts main LLM
    monkeypatch.setenv('NARA_AI_ENABLED', '1')
    now_t = time.monotonic()
    tf = _floor_referenced_camera_tf(cam_x=0.0, cam_y=0.0, cam_z=1.34)
    k = np.array([[220.0, 0.0, 160.0], [0.0, 220.0, 120.0], [0.0, 0.0, 1.0]], dtype=float)
    packet = (np.zeros((240, 320, 3), dtype=np.uint8), np.full((240, 320), 4.0, dtype=np.float32), k, tf, 50.0, now_t)
    door_entry = {
        'id': 'portal-4', 'x': 1.85, 'y': 0.0, 'yaw': 0.0, 'width_m': 1.61,
        'frame_id': 'map', 'bbox': [0.28, 0.15, 0.72, 0.90],
        'state': 'unknown', 'blocking_surface_measured': False,
    }
    svc = MappingService.__new__(MappingService)
    svc.lock = threading.RLock()
    svc.generation = 1
    svc.fixed_frame = 'map'
    svc.suspended = False
    svc.future = None
    svc.vlm_retry_after = 0.0
    svc.handle_observation = None
    svc.handle_session_until = 0.0
    svc.handle_session_generation = 0
    svc.door_inspections = {}
    svc.door_opening_evidence = {}
    svc.slam_poses = {}
    svc.persistence_status = {'map_id': 'map-r3', 'localization': 'current_session'}
    svc.store = SimpleNamespace(manifest={'map_id': 'map-r3'})
    svc.closed_doors = SimpleNamespace(snapshot=lambda _p: [])
    svc.events = PerceptionEvents()
    svc.memory = VisitMemory(None, 'map-r3')
    svc.memory.latest_pose = (0.0, 0.0, 0.0)
    svc.packet = packet
    preview = {'received_at': now_t, 'capture_pose': [0.0, 0.0, 0.0], 'doors': [door_entry], 'door_candidates': []}
    svc.detection_preview = preview
    svc.detection_frames = deque([preview], maxlen=12)
    svc._direct_motion_active = lambda: False
    calls = []
    svc.request_door_inspection = lambda did, **kw: (calls.append(did) or {'accepted': True})

    # Active chat turn -> deferred
    svc.node = SimpleNamespace(chat_in_flight=True, last_chat_activity_at=0.0)
    assert svc._schedule_frontal_door_inspection() is False
    assert calls == []

    # Recent chat turn (3 s ago) -> deferred
    svc.node = SimpleNamespace(chat_in_flight=False, last_chat_activity_at=now_t - 3.0)
    assert svc._schedule_frontal_door_inspection() is False
    assert calls == []

    # Chat quiet (> 8 s) -> allowed once, then held by 25 s cooldown
    svc.node = SimpleNamespace(chat_in_flight=False, last_chat_activity_at=now_t - 12.0)
    assert svc._schedule_frontal_door_inspection() is True
    assert calls == ['portal-4']


def test_dispatch_perception_event_defers_background_vlm_during_chat_and_keeps_urgent_door(monkeypatch):
    from nara_perception_events import PerceptionEvents
    from nara_rgbd_mapping import MappingService

    monkeypatch.setenv('NARA_AI_ENABLED', '1')
    now_t = time.monotonic()
    tf = _floor_referenced_camera_tf(cam_x=0.0, cam_y=0.0, cam_z=1.34)
    k = np.array([[220.0, 0.0, 160.0], [0.0, 220.0, 120.0], [0.0, 0.0, 1.0]], dtype=float)
    packet = (np.zeros((240, 320, 3), dtype=np.uint8), np.full((240, 320), 4.0, dtype=np.float32), k, tf, 50.0, now_t)

    class _TrackedRLock:
        def __init__(self):
            self._rlock = threading.RLock()
            self.depth = 0
        def __enter__(self):
            self._rlock.acquire()
            self.depth += 1
            return self
        def __exit__(self, *exc):
            self.depth -= 1
            self._rlock.release()

    submitted = []
    chat_check_depths = []
    dummy_memory = SimpleNamespace(
        reserve=lambda capture, assoc=None: None,
        reuse_room_entry_capture=lambda capture: None,
    )
    svc = MappingService.__new__(MappingService)
    svc.lock = _TrackedRLock()
    svc.generation = 1
    svc.fixed_frame = 'map'
    svc.suspended = False
    svc.future = None
    svc.vlm_retry_after = 0.0
    svc.status = {}
    svc.door_inspections = {}
    svc.events = PerceptionEvents()
    svc._associate = None
    svc._direct_motion_active = lambda: False
    svc._schedule_handle_observation = lambda: None
    svc._schedule_room_entry = lambda: None
    svc._schedule_frontal_door_inspection = lambda: False
    svc.worker = SimpleNamespace(
        submit=lambda fn, pkt, model, capture, gen, tmap, mem: (
            submitted.append(capture['tag']) or SimpleNamespace(done=lambda: True)
        )
    )
    orig_chat_active = svc._chat_recently_active
    def _spy_chat_active(*args, **kwargs):
        chat_check_depths.append(svc.lock.depth)
        return orig_chat_active(*args, **kwargs)
    svc._chat_recently_active = _spy_chat_active

    # Queue background room_inspection and room_entry jobs
    cap_insp = {'tag': 'room_inspection', 'region_id': 'reg-1', 'context_role': 'interior'}
    cap_entry = {'tag': 'room_entry', 'region_id': 'reg-1', 'context_role': 'interior'}
    assert svc.events.submit('room_inspection', 'reg-1:1', 'reg-1', (packet, cap_insp, 1, SimpleNamespace(), dummy_memory))
    assert svc.events.submit('room_entry', 'reg-1:2', 'reg-1', (packet, cap_entry, 1, SimpleNamespace(), dummy_memory))

    # 1. While chat is in-flight -> background room_inspection & room_entry MUST stay deferred
    svc.node = SimpleNamespace(chat_in_flight=True, last_chat_activity_at=0.0, navigation=None)
    svc._dispatch_perception_event()
    assert submitted == []
    assert svc.events.has_pending({'room_inspection'}) and svc.events.has_pending({'room_entry'})
    assert chat_check_depths and all(d == 0 for d in chat_check_depths)

    # 2. Within 8 s post-chat grace window -> background VLM STILL deferred
    svc.node = SimpleNamespace(chat_in_flight=False, last_chat_activity_at=now_t - 3.0, navigation=None)
    svc._dispatch_perception_event()
    assert submitted == []

    # 3. Urgent user requested_door MUST still dispatch immediately even while chat is active
    svc.node = SimpleNamespace(chat_in_flight=True, last_chat_activity_at=now_t, navigation=None)
    cap_door = {'tag': 'requested_door', 'region_id': 'reg-1', 'context_role': 'interior'}
    assert svc.events.submit('requested_door', 'door:portal-1', 'reg-1', (packet, cap_door, 1, SimpleNamespace(), dummy_memory))
    svc._dispatch_perception_event()
    assert submitted == ['requested_door']
    assert svc.events.has_pending({'room_inspection'}) and svc.events.has_pending({'room_entry'})

    # 4. After chat grace expires (> 8 s) -> deferred room_entry & room_inspection resume cleanly
    svc.future = None
    svc.node = SimpleNamespace(chat_in_flight=False, last_chat_activity_at=now_t - 12.0, navigation=None)
    svc._dispatch_perception_event()
    svc.future = None
    svc._dispatch_perception_event()
    assert submitted == ['requested_door', 'room_entry', 'room_inspection']
    assert all(d == 0 for d in chat_check_depths)


def test_medium_range_cross_corridor_ceiling_beam_and_bookshelf_rejected():
    from nara_door_vision import (
        DoorVisionDetector,
        MAX_EDGE_DOOR_WIDTH_M,
        _frame_has_3d_header_or_flanks,
        _frame_has_interior_recess,
    )
    from nara_place_geometry import visual_door_geometry

    tf = _floor_referenced_camera_tf(cam_x=0.0, cam_y=0.0, cam_z=1.34)
    k = np.array([[200.0, 0.0, 160.0], [0.0, 200.0, 120.0], [0.0, 0.0, 1.0]], dtype=float)
    h, w = 240, 320

    # (a) Medium-range (~5.8 m) cross-corridor walls with a COPLANAR overhead ceiling beam at z in [2.61, 2.80]:
    # Even when the ceiling beam sits at the exact same x=5.8 m plane as the jambs, z > 2.45 m MUST reject it!
    depth_beam_corr = np.full((h, w), 18.0, dtype=np.float32)
    # Ceiling beam at x=5.8 m, z in [2.61, 2.80] -> v = 120 - 200*(z-1.34)/5.8 -> v in [70, 76]
    depth_beam_corr[70:77, 100:220] = 5.8
    # Jambs at y=+-1.2 m (width=2.4 m <= 2.6 m) at x=5.8 m
    fake_geom_beam = {
        'x': 5.8, 'y': 0.0, 'z': 1.25, 'yaw': 0.0, 'width_m': 2.4,
        'jambs': [[5.8, 1.2, 1.25], [5.8, -1.2, 1.25]],
        'frame_outline_3d': [[5.8, 1.2, 0.0], [5.8, 1.2, 2.50], [5.8, -1.2, 2.50], [5.8, -1.2, 0.0]],
    }
    assert _frame_has_3d_header_or_flanks(depth_beam_corr, k, tf, fake_geom_beam, [118 / w, 77 / h, 202 / w, 166 / h]) is False

    # And a 3.2 m wide cross-corridor pair at 5.8 m exceeds MAX_EDGE_DOOR_WIDTH_M = 2.60 m
    depth_wide = np.full((h, w), 18.0, dtype=np.float32)
    depth_wide[75:175, 100:110] = 5.8
    depth_wide[75:175, 210:220] = 5.8
    wide_prop = {'bbox': [105 / w, 75 / h, 215 / w, 175 / h], 'width_basis': 'clear_aperture'}
    assert visual_door_geometry(wide_prop, depth_wide, k, tf, max_width_m=MAX_EDGE_DOOR_WIDTH_M) is None

    # (b) Solid-backed bookshelf: interior shelves/books sit right behind the jambs (along <= 0.12 m < 0.18 m)
    depth_shelf = np.full((h, w), 5.0, dtype=np.float32)
    # Uneven stepped shelf depths 5.00..5.10 m inside bbox (no doorway recess!)
    depth_shelf[70:190, 120:200] = 5.05
    shelf_geom = {'x': 5.0, 'y': 0.0, 'yaw': 0.0, 'width_m': 1.2}
    assert _frame_has_interior_recess(depth_shelf, k, tf, shelf_geom, [120 / w, 70 / h, 200 / w, 190 / h]) is False

    # Open doorway with room interior at 7.0 m (along = +2.0 m >= 0.18 m) passes _frame_has_interior_recess
    depth_open = np.full((h, w), 7.0, dtype=np.float32)
    assert _frame_has_interior_recess(depth_open, k, tf, shelf_geom, [120 / w, 70 / h, 200 / w, 190 / h]) is True


def test_self_body_guard_rejects_0766m_tray_and_keeps_external_furniture():
    from nara_detection_preview import (
        is_valid_object_elevation,
        proposal_has_valid_object_elevation,
    )

    tf = _floor_referenced_camera_tf(cam_x=0.0, cam_y=0.0, cam_z=1.34)
    k = np.array([[110.0, 0.0, 160.0], [0.0, 110.0, 120.0], [0.0, 0.0, 1.0]], dtype=float)
    shape = (240, 320)

    # Exact r2_04b reproduction: self-footrest/tray at depth_m=0.766 m (previously 1.6 cm past 0.75 m!)
    tray_low_pts = np.column_stack((np.full(30, 0.766), np.linspace(-0.20, 0.05, 30), np.linspace(0.32, 0.44, 30)))
    assert is_valid_object_elevation(tray_low_pts, tf) is False

    # Bottom-pinned wheelchair tray plate at depth 0.82 m, z up to 0.88 m
    tray_plate_pts = np.column_stack((np.full(30, 0.82), np.linspace(-0.25, 0.05, 30), np.linspace(0.70, 0.88, 30)))
    assert is_valid_object_elevation(tray_plate_pts, tf, bbox=[0.30, 0.88, 0.42, 0.99]) is False

    # Real external chair at 1.35 m forward, z in [0.15, 0.90] still passes
    depth_chair, pts_chair, bbox_chair = _depth_frame_for_world_box(
        k, tf, shape, (1.35, 1.50), (-0.25, 0.25), (0.15, 0.90)
    )
    assert is_valid_object_elevation(pts_chair, tf, bbox=bbox_chair) is True
    assert proposal_has_valid_object_elevation(bbox_chair, depth_chair, k, tf) is True


def test_current_door_observations_deduplicates_overlapping_frame_and_leaf():
    from backend.agent.context import _same_projected_door, current_door_observations

    # Inner closed leaf sitting cleanly inside its outer doorway frame (IoU ~ 0.56 < 0.65, containment = 1.0)
    frame_box = {'bbox': [0.32, 0.35, 0.46, 0.65]}
    inner_leaf = {'bbox': [0.34, 0.39, 0.44, 0.63]}
    assert _same_projected_door(frame_box, inner_leaf) is True

    # Tiny distant doorway seen THROUGH a huge foreground open doorway must NOT merge (scale ratio < 0.35)
    huge_foreground = {'bbox': [0.10, 0.10, 0.70, 0.95]}
    tiny_distant = {'bbox': [0.35, 0.38, 0.46, 0.62]}
    assert _same_projected_door(huge_foreground, tiny_distant) is False

    # End-to-end current_door_observations: overlapping jamb-* + closed-door-* emit ONE door, never two!
    now_t = time.monotonic()
    jamb_cand = {
        'id': 'jamb-0f72451ae943', 'frame_id': 'map', 'x': 5.0, 'y': 2.0, 'yaw': 0.0,
        'bbox': frame_box['bbox'], 'component': 'door_frame',
        'frame_geometry_status': 'jamb_depth_measured', 'state': 'unknown',
    }
    leaf_cand = {
        'id': 'closed-door-bb1107784634', 'frame_id': 'map',
        'bbox': inner_leaf['bbox'], 'component': 'door_leaf',
        'state': 'closed_hypothesis', 'current_depth_verified': True,
    }
    preview = {
        'received_at': now_t, 'capture_pose': [0.0, 0.0, 0.0],
        'doors': [], 'door_candidates': [jamb_cand, leaf_cand],
    }
    mapping = SimpleNamespace(
        lock=threading.RLock(), fixed_frame='map', suspended=False, generation=1,
        store=SimpleNamespace(manifest={'map_id': 'map-dedup'}),
        packet=None, slam_poses={},
        memory=SimpleNamespace(lock=threading.RLock(), latest_pose=(0.0, 0.0, 0.0), portals=[]),
        detection_preview=preview, detection_frames=deque([preview], maxlen=8),
        closed_doors=SimpleNamespace(snapshot=lambda _p=None: []),
    )
    snapshot = {
        'frame_id': 'map', 'sensor_age_s': 0.1,
        'persistence': {'map_id': 'map-dedup', 'localization': 'slam_live'},
        'semantic_memory': {'last_visit_pose': [0.0, 0.0, 0.0], 'portals': []},
        'closed_doors': [{
            'id': 'closed-door-bb1107784634', 'frame_id': 'map',
            'position': [5.0, 2.0, 1.1], 'state': 'closed_hypothesis', 'kind': 'solid',
            'source': 'vlm_with_rgbd_surface_support', 'semantic_age_s': 2.0, 'age_s': 2.0,
            'capture_pose': {'x': 0.0, 'y': 0.0, 'yaw': 0.0},
        }],
    }
    observed = current_door_observations(mapping, snapshot)
    assert len(observed) == 1
    assert observed[0]['id'] == 'closed-door-bb1107784634'

    # Exact Round 2 Row 86 regression: measured jamb-* in view['doors'] overlapping a closed-door-*
    # leaf in view['door_candidates'] (even when glass depth places closed_door position > 0.65 m away)
    # MUST deduplicate to 1 fail-closed door, never "Vejo 2"!
    row86_jamb = {
        'id': 'jamb-0f72451ae943', 'frame_id': 'map', 'x': -0.266, 'y': 1.433, 'yaw': 0.0,
        'width_m': 1.828, 'bbox': [0.3266, 0.3792, 0.4586, 0.6000],
        'component': 'clear_aperture', 'source': 'opencv_rgbd_edges', 'state': 'unknown',
    }
    row86_leaf = {
        'id': 'closed-door-bb1107784634', 'frame_id': 'map',
        'bbox': [0.3446, 0.4037, 0.4413, 0.5687], 'component': 'door_leaf',
        'source': 'current_rgbd_closed_door_projection', 'state': 'unknown_hypothesis',
        'current_depth_verified': True,
    }
    row86_pose = [2.477, -3.357, 1.516]
    row86_preview = {
        'received_at': time.monotonic(), 'capture_pose': row86_pose,
        'doors': [row86_jamb], 'door_candidates': [row86_leaf],
    }
    row86_mapping = SimpleNamespace(
        lock=threading.RLock(), fixed_frame='map', suspended=False, generation=1,
        store=SimpleNamespace(manifest={'map_id': 'map-dedup'}),
        packet=None, slam_poses={},
        memory=SimpleNamespace(lock=threading.RLock(), latest_pose=tuple(row86_pose), portals=[]),
        detection_preview=row86_preview, detection_frames=deque([row86_preview], maxlen=8),
        closed_doors=SimpleNamespace(snapshot=lambda _p=None: []),
    )
    row86_snapshot = {
        'frame_id': 'map', 'sensor_age_s': 0.1,
        'persistence': {'map_id': 'map-dedup', 'localization': 'slam_live'},
        'semantic_memory': {'last_visit_pose': row86_pose, 'portals': []},
        'closed_doors': [{
            'id': 'closed-door-bb1107784634', 'frame_id': 'map',
            'position': [-0.266, 2.50, 1.1], 'state': 'unknown_hypothesis', 'kind': 'glass_sliding',
            'source': 'vlm_with_rgbd_surface_support', 'semantic_age_s': 2.0, 'age_s': 2.0,
            'capture_pose': {'x': row86_pose[0], 'y': row86_pose[1], 'yaw': row86_pose[2]},
        }],
    }
    row86_obs = current_door_observations(row86_mapping, row86_snapshot)
    assert len(row86_obs) == 1
    assert row86_obs[0]['state'] in {'closed_hypothesis', 'unknown_hypothesis'}
    assert row86_obs[0].get('glass_barrier_detected') is True


def test_round4_room101_and_room102_frame_leaf_dedup_and_geometry_resolution():
    from backend.agent.context import current_door_geometry, current_door_observations

    now_t = time.monotonic()

    # 1. Exact Round 3 Row 112/113 (Room 101): portal-1 in view['doors'] + nested closed-door-* in
    #    view['door_candidates'] -> current_door_geometry('closed-door-...') MUST resolve portal-1's
    #    calibrated 3D jamb geometry (never stop at geometry-less leaf_cand and return None)!
    r101_pose = [0.0, 0.0, 1.539]
    r101_portal = {
        'id': 'portal-1', 'frame_id': 'map', 'x': -0.331, 'y': 2.061, 'yaw': -np.pi / 2.0,
        'width_m': 1.59, 'tracking_status': 'confirmed',
        'bbox': [0.2469, 0.2854, 0.5695, 0.8146], 'component': 'clear_aperture',
        'source': 'opencv_rgbd_edges', 'state': 'unknown',
    }
    r101_leaf = {
        'id': 'closed-door-2d0439072503', 'frame_id': 'map',
        'bbox': [0.3103, 0.3616, 0.5452, 0.7260], 'component': 'door_leaf',
        'source': 'current_rgbd_closed_door_projection', 'state': 'unknown_hypothesis',
        'current_depth_verified': True,
    }
    r101_preview = {
        'received_at': now_t, 'capture_pose': r101_pose,
        'doors': [r101_portal], 'door_candidates': [r101_leaf],
    }
    r101_mapping = SimpleNamespace(
        lock=threading.RLock(), fixed_frame='map', suspended=False, generation=1,
        store=SimpleNamespace(manifest={'map_id': 'map-r4'}),
        packet=None, slam_poses={},
        memory=SimpleNamespace(lock=threading.RLock(), latest_pose=tuple(r101_pose), portals=[r101_portal]),
        detection_preview=r101_preview, detection_frames=deque([r101_preview], maxlen=8),
        closed_doors=SimpleNamespace(snapshot=lambda _p=None: []),
    )
    r101_snapshot = {
        'frame_id': 'map', 'sensor_age_s': 0.1,
        'persistence': {'map_id': 'map-r4', 'localization': 'slam_live'},
        'semantic_memory': {'last_visit_pose': r101_pose, 'portals': [r101_portal]},
        'closed_doors': [{
            'id': 'closed-door-2d0439072503', 'frame_id': 'map',
            'position': [-0.33, 2.10, 1.1], 'state': 'unknown_hypothesis', 'kind': 'unknown',
            'source': 'vlm_with_rgbd_surface_support', 'semantic_age_s': 2.0, 'age_s': 2.0,
            'capture_pose': {'x': r101_pose[0], 'y': r101_pose[1], 'yaw': r101_pose[2]},
        }],
    }
    obs_101 = current_door_observations(r101_mapping, r101_snapshot)
    assert len(obs_101) == 1
    assert obs_101[0]['id'] == 'portal-1'
    assert obs_101[0]['state'] == 'closed_hypothesis'
    # Even when targeted by leaf ID, current_door_geometry resolves portal-1's calibrated 3D frame!
    geom_101 = current_door_geometry(r101_mapping, r101_snapshot, 'closed-door-2d0439072503')
    assert geom_101 is not None
    assert geom_101['portal_id'] == 'portal-1'
    assert abs(geom_101['x'] - (-0.331)) < 1e-3 and abs(geom_101['y'] - 2.061) < 1e-3
    assert geom_101['portal_geometry_verified'] is True

    # 2. Exact Round 3 Row 133 (Room 102 close at 1.5 m): doors=[], door_candidates has
    #    portal-12 (door_frame, jamb_depth_measured) + nested closed-door-e80b4b1969d1 (door_leaf).
    #    MUST deduplicate to ONE fail-closed door (never "Vejo 2"), carry observed_portal_id='portal-12',
    #    and resolve portal-12's calibrated 3D jamb geometry cleanly!
    r102_pose = [10.262, 2.337, -0.342]
    r102_frame = {
        'id': 'portal-12', 'frame_id': 'map', 'x': 11.942, 'y': 1.739, 'yaw': -0.342,
        'bbox': [0.2937, 0.2507, 0.6664, 0.8917], 'component': 'door_frame',
        'frame_geometry_status': 'jamb_depth_measured', 'source': 'opencv_rgbd_edges', 'state': 'unknown',
    }
    r102_leaf = {
        'id': 'closed-door-e80b4b1969d1', 'frame_id': 'map',
        'bbox': [0.3168, 0.3980, 0.6094, 0.7270], 'component': 'door_leaf',
        'source': 'current_rgbd_closed_door_projection', 'state': 'unknown_hypothesis',
        'current_depth_verified': True,
    }
    r102_preview = {
        'received_at': now_t, 'capture_pose': r102_pose,
        'doors': [], 'door_candidates': [r102_frame, r102_leaf],
    }
    r102_stored_portal = {**r102_frame, 'width_m': 1.60, 'tracking_status': 'confirmed'}
    r102_mapping = SimpleNamespace(
        lock=threading.RLock(), fixed_frame='map', suspended=False, generation=1,
        store=SimpleNamespace(manifest={'map_id': 'map-r4'}),
        packet=None, slam_poses={},
        memory=SimpleNamespace(lock=threading.RLock(), latest_pose=tuple(r102_pose), portals=[r102_stored_portal]),
        detection_preview=r102_preview, detection_frames=deque([r102_preview], maxlen=8),
        closed_doors=SimpleNamespace(snapshot=lambda _p=None: []),
    )
    r102_snapshot = {
        'frame_id': 'map', 'sensor_age_s': 0.1,
        'persistence': {'map_id': 'map-r4', 'localization': 'slam_live'},
        'semantic_memory': {'last_visit_pose': r102_pose, 'portals': [r102_stored_portal]},
        'closed_doors': [{
            'id': 'closed-door-e80b4b1969d1', 'frame_id': 'map',
            'position': [11.94, 2.10, 1.1], 'state': 'unknown_hypothesis', 'kind': 'glass_sliding',
            'source': 'vlm_with_rgbd_surface_support', 'semantic_age_s': 2.0, 'age_s': 2.0,
            'capture_pose': {'x': r102_pose[0], 'y': r102_pose[1], 'yaw': r102_pose[2]},
        }],
    }
    obs_102 = current_door_observations(r102_mapping, r102_snapshot)
    assert len(obs_102) == 1
    assert obs_102[0]['id'] == 'closed-door-e80b4b1969d1'
    assert obs_102[0]['observed_portal_id'] == 'portal-12'
    assert obs_102[0]['traversable'] is False
    geom_102 = current_door_geometry(r102_mapping, r102_snapshot, 'closed-door-e80b4b1969d1')
    assert geom_102 is not None
    assert geom_102['portal_id'] == 'portal-12'
    assert abs(geom_102['x'] - 11.942) < 1e-3


def test_round4_active_crossing_preserves_open_confirmation_and_fails_closed_on_block_or_new_turn():
    from backend.agent.context import confirm_real_sensor_opening
    from backend.agent.door_crossing import choose_observed_approach

    now = 1000.0
    portal = {
        'id': 'portal-2', 'x': -0.226, 'y': -2.129, 'yaw': np.pi / 2.0, 'width_m': 1.603,
        'frame_id': 'map', 'tracking_status': 'confirmed',
        'frame_outline_3d': [
            [-1.028, -2.129, 0.0], [-1.028, -2.129, 2.1],
            [0.576, -2.129, 2.1], [0.576, -2.129, 0.0],
        ],
    }

    def _make_packet(pose, *, blocked_leaf=False, stamp_mono=now - 0.1):
        cam_x = pose[0] - 0.41 * float(np.cos(pose[2]))
        cam_y = pose[1] - 0.41 * float(np.sin(pose[2]))
        fwd = np.array([float(np.cos(pose[2])), float(np.sin(pose[2])), 0.0], dtype=float)
        up = np.array([0.0, 0.0, 1.0], dtype=float)
        right = np.cross(fwd, up)
        tf = np.eye(4, dtype=float)
        tf[:3, 0] = right
        tf[:3, 1] = -up
        tf[:3, 2] = fwd
        tf[:3, 3] = [cam_x, cam_y, 1.34]
        k = np.array([[224.07, 0.0, 320.0], [0.0, 224.07, 240.0], [0.0, 0.0, 1.0]], dtype=float)
        rgb = np.zeros((480, 640, 3), dtype=np.uint8)
        u_g, v_g = np.meshgrid(np.arange(640, dtype=np.float32), np.arange(480, dtype=np.float32))
        rays_cam = np.stack([(u_g - 320.0) / 224.07, (v_g - 240.0) / 224.07, np.ones_like(u_g)], axis=-1)
        rays_map = rays_cam @ tf[:3, :3].T
        depth = np.full((480, 640), 5.0, dtype=np.float32)
        vy = rays_map[..., 1] < -1e-4
        tw = np.where(vy, (-2.129 - cam_y) / np.where(vy, rays_map[..., 1], -1.0), 1e6)
        hx = cam_x + tw * rays_map[..., 0]
        hz = 1.34 + tw * rays_map[..., 2]
        in_op = (hx > -1.028) & (hx < 0.576) & (hz >= 0.0) & (hz <= 2.1)
        on_wall = vy & (tw > 0.25) & (tw < 5.0) & (np.ones_like(in_op) if blocked_leaf else (~in_op))
        depth[on_wall] = tw[on_wall].astype(np.float32)
        return (rgb, depth, k, tf, 100.0, stamp_mono)

    def _clear_lidar_rays(range_m=3.5, hit=False):
        angles = np.linspace(-0.45, 0.45, 25)
        ends = [[float(range_m * np.cos(a)), float(range_m * np.sin(a))] for a in angles]
        return {'origin': [0.0, 0.0], 'ends': ends, 'hits': [bool(hit)] * len(ends)}

    # 1. choose_observed_approach keeps an already-free frontal observation pose (no wasted micro-approach!)
    grid = np.zeros((200, 200), dtype=np.int8)
    meta = {'origin': [-5.0, -5.0], 'resolution': 0.05}
    already_frontal = [-0.037, -0.342, -1.764]
    kept_goal = choose_observed_approach(portal, already_frontal, grid, meta)
    assert kept_goal is not None
    assert np.allclose(kept_goal, already_frontal, atol=1e-4)

    # 2. Initial fresh confirmation at standoff 1.78 m latches active crossing on motion_epoch=7
    open_ev = {
        'source': 'frontal_rgbd_vlm', 'door_id': 'portal-2', 'frame_id': 'map',
        'map_id': 'map-r4', 'generation': 1,
        'received_at': now - 3.0, 'recorded_monotonic': now - 3.0,
        'camera_range_m': 2.18, 'distance_m': 1.78, 'standoff_m': 1.78, 'incidence_deg': 8.6,
        'candidate': 'door', 'leaf_state': 'open', 'state': 'open', 'visual_state': 'open',
        'passage_class': 'open_passage', 'status': 'open_confirmed',
        'blocking_surface_measured': False, 'glass_cues_visible': False,
        'floor_continues_unbroken': True, 'interior_clearly_visible': True,
        'open_visual_confirmed': True, 'portal_confirmed': True,
    }
    node = SimpleNamespace(
        lock=threading.RLock(),
        motion_epoch=7,
        stop_requested=False,
        chat_in_flight=True,
        last_chat_activity_at=now - 0.5,
        last_decision={'action_type': 'cross_door', 'target_id': 'portal-2'},
        navigation=SimpleNamespace(active=True),
        scan_times={'front': now},
        safety_rays={'front': _clear_lidar_rays(3.5, hit=False)},
    )
    pkt_init = _make_packet(already_frontal, blocked_leaf=False, stamp_mono=now - 0.1)
    snap_init = {
        'frame_id': 'map', 'sensor_age_s': 0.1,
        'persistence': {'map_id': 'map-r4', 'localization': 'slam_live'},
        'semantic_memory': {'last_visit_pose': already_frontal, 'portals': [portal]},
        'closed_doors': [], 'door_opening_evidence': {'portal-2': open_ev},
    }
    mapping = SimpleNamespace(
        lock=threading.RLock(), fixed_frame='map', suspended=False, generation=1,
        store=SimpleNamespace(manifest={'map_id': 'map-r4'}),
        packet=pkt_init, node=node, door_opening_evidence={'portal-2': open_ev},
    )
    v0 = confirm_real_sensor_opening(mapping, snap_init, portal, packet=pkt_init, node=node, now=now)
    assert v0['confirmed'] is True

    # 3. 35 s later (during Stage 2/3 of the SAME cross_door turn on epoch 7) at close standoff 0.50 m
    #    where bottom rows FOV-clip AND VLM verdict is >20 s old: MUST preserve confirmation while live
    #    RGB-D and LiDAR show ZERO blocking surface/obstacle!
    t_stage2 = now + 35.0
    close_pose = [-0.226, -2.129 + 0.50, -np.pi / 2.0]
    node.scan_times = {'front': t_stage2}
    node.safety_rays = {'front': _clear_lidar_rays(3.5, hit=False)}
    pkt_close = _make_packet(close_pose, blocked_leaf=False, stamp_mono=t_stage2 - 0.1)
    snap_close = {**snap_init, 'semantic_memory': {'last_visit_pose': close_pose, 'portals': [portal]}}
    v1 = confirm_real_sensor_opening(mapping, snap_close, portal, packet=pkt_close, node=node, now=t_stage2)
    assert v1['confirmed'] is True
    assert v1['state'] == 'open_measured'

    # 4. If a real blocking door/obstacle appears at 0.50 m -> IMMEDIATELY fails closed & revokes latch!
    pkt_blocked = _make_packet(close_pose, blocked_leaf=True, stamp_mono=t_stage2 + 0.2)
    v_blocked = confirm_real_sensor_opening(mapping, snap_close, portal, packet=pkt_blocked, node=node, now=t_stage2 + 0.3)
    assert v_blocked['confirmed'] is False
    assert v_blocked['state'] == 'closed_hypothesis'
    assert v_blocked['reason'] == 'rgbd_blocking_surface'

    # 5. Re-latch fresh, then verify LiDAR barrier at 0.50 m ALSO immediately fails closed!
    open_ev2 = {**open_ev, 'received_at': t_stage2 + 1.0, 'recorded_monotonic': t_stage2 + 1.0}
    mapping.door_opening_evidence = {'portal-2': open_ev2}
    snap_re = {**snap_init, 'door_opening_evidence': {'portal-2': open_ev2}}
    node.scan_times = {'front': t_stage2 + 2.0}
    node.safety_rays = {'front': _clear_lidar_rays(3.5, hit=False)}
    assert confirm_real_sensor_opening(
        mapping, snap_re, portal, packet=_make_packet(already_frontal, stamp_mono=t_stage2 + 1.9), node=node, now=t_stage2 + 2.0
    )['confirmed'] is True
    node.scan_times = {'front': t_stage2 + 30.0}
    node.safety_rays = {'front': _clear_lidar_rays(0.50, hit=True)}
    v_lidar = confirm_real_sensor_opening(
        mapping, snap_close, portal, packet=_make_packet(close_pose, stamp_mono=t_stage2 + 29.9), node=node, now=t_stage2 + 30.0
    )
    assert v_lidar['confirmed'] is False
    assert v_lidar['reason'] == 'lidar_blocking_barrier'

    # 6. Once the turn finishes (last_chat_activity_at stamped after confirmed_at), a NEW turn
    #    with stale (>20 s) VLM MUST fail closed (never reuse previous turn's crossing latch)!
    t_fresh = t_stage2 + 40.0
    open_ev3 = {**open_ev, 'received_at': t_fresh - 2.0, 'recorded_monotonic': t_fresh - 2.0}
    mapping.door_opening_evidence = {'portal-2': open_ev3}
    snap_fresh = {**snap_init, 'door_opening_evidence': {'portal-2': open_ev3}}
    node.scan_times = {'front': t_fresh}
    node.safety_rays = {'front': _clear_lidar_rays(3.5, hit=False)}
    node.last_chat_activity_at = t_fresh - 1.0
    assert confirm_real_sensor_opening(
        mapping, snap_fresh, portal, packet=_make_packet(already_frontal, stamp_mono=t_fresh - 0.1), node=node, now=t_fresh
    )['confirmed'] is True
    # Turn 1 finishes -> _exit_chat_turn stamps last_chat_activity_at > confirmed_at
    node.last_chat_activity_at = t_fresh + 5.0
    t_new_turn = t_fresh + 30.0
    node.scan_times = {'front': t_new_turn}
    v_new_turn = confirm_real_sensor_opening(
        mapping, snap_fresh, portal, packet=_make_packet(already_frontal, stamp_mono=t_new_turn - 0.1), node=node, now=t_new_turn
    )
    assert v_new_turn['confirmed'] is False
    assert v_new_turn['reason'] == 'missing_frontal_vlm_verdict'


def test_round5_room105_oblique_portal_parallax_and_opposite_closed_glass_door():
    from backend.agent.context import (
        _has_overlapping_closed_or_glass_cue,
        confirm_real_sensor_opening,
        current_door_observations,
    )
    from backend.agent.door_crossing import lidar_doorway_pass_through

    now = time.monotonic()
    # Exact Round 5 Room 105 geometry (world frame: corridor south wall y=-2.0, open doorway at x=12.0,
    # doorposts at x=11.11 and x=12.89 size 0.16x0.30 -> inner opening x in [11.19, 12.81], width 1.62 m).
    # Robot facing Room 105 south with opposite Room 102 closed glass door behind at (12.0, +2.30).
    pose = [12.118, -0.318, -1.564]
    cam_x = pose[0] - 0.41 * float(np.cos(pose[2]))
    cam_y = pose[1] - 0.41 * float(np.sin(pose[2]))
    fwd = np.array([float(np.cos(pose[2])), float(np.sin(pose[2])), 0.0], dtype=float)
    up = np.array([0.0, 0.0, 1.0], dtype=float)
    right = np.cross(fwd, up)
    tf = np.eye(4, dtype=float)
    tf[:3, 0] = right
    tf[:3, 1] = -up
    tf[:3, 2] = fwd
    tf[:3, 3] = [cam_x, cam_y, 1.34]
    k = np.array([[224.07, 0.0, 320.0], [0.0, 224.07, 240.0], [0.0, 0.0, 1.0]], dtype=float)
    rgb = np.zeros((480, 640, 3), dtype=np.uint8)

    def _raycast_room105_rgbd(*, blocked_leaf=False):
        u_g, v_g = np.meshgrid(np.arange(640, dtype=np.float32), np.arange(480, dtype=np.float32))
        rays_cam = np.stack([(u_g - 320.0) / 224.07, (v_g - 240.0) / 224.07, np.ones_like(u_g)], axis=-1)
        rays_map = rays_cam @ tf[:3, :3].T
        depth = np.full((480, 640), 5.89, dtype=np.float32)
        vy = rays_map[..., 1] < -1e-4
        tw = np.where(vy, (-2.00 - cam_y) / np.where(vy, rays_map[..., 1], -1.0), 1e6)
        hx = cam_x + tw * rays_map[..., 0]
        hz = 1.34 + tw * rays_map[..., 2]
        in_op = (hx > 11.19) & (hx < 12.81) & (hz >= 0.0) & (hz <= 2.20)
        on_wall = vy & (tw > 0.25) & (tw < 5.89) & (np.ones_like(in_op) if blocked_leaf else (~in_op))
        depth[on_wall] = tw[on_wall].astype(np.float32)
        return (rgb, depth, k, tf, 165.59, now - 0.1)

    def _raycast_room105_hokuyo(*, blocked_obstacle=False):
        ox = pose[0] + 0.59 * float(np.cos(pose[2]))
        oy = pose[1] + 0.59 * float(np.sin(pose[2]))
        c_r, s_r = float(np.cos(pose[2])), float(np.sin(pose[2]))
        ends_base, hits = [], []
        for a in np.linspace(-np.pi, np.pi, 720, endpoint=False):
            wa = pose[2] + float(a)
            dx, dy = float(np.cos(wa)), float(np.sin(wa))
            best_t = 5.89
            if dy < -1e-6:
                t = (-1.90 - oy) / dy
                hx = ox + t * dx
                if 0.1 < t < best_t and (blocked_obstacle or hx <= 11.19 or hx >= 12.81):
                    best_t = t
                t2 = (-1.85 - oy) / dy
                hx2 = ox + t2 * dx
                if 0.1 < t2 < best_t and ((11.03 <= hx2 <= 11.19) or (12.81 <= hx2 <= 12.97)):
                    best_t = t2
            for px_face in (11.19, 12.81):
                if abs(dx) > 1e-6:
                    t3 = (px_face - ox) / dx
                    hy3 = oy + t3 * dy
                    if 0.1 < t3 < best_t and (-2.15 <= hy3 <= -1.85):
                        best_t = t3
            if dy > 1e-6:
                t4 = (1.90 - oy) / dy
                if 0.1 < t4 < best_t:
                    best_t = t4
            r = min(best_t, 4.0)
            wx, wy = ox + r * dx, oy + r * dy
            ends_base.append([c_r * (wx - pose[0]) + s_r * (wy - pose[1]),
                              -s_r * (wx - pose[0]) + c_r * (wy - pose[1])])
            hits.append(best_t < 4.0)
        return {'origin': [0.59, 0.0], 'ends': ends_base, 'hits': hits}

    # Stored portal registered from oblique 12m corridor drive: shifted +0.24 m laterally & -0.17 m depth
    oblique_portal = {
        'id': 'portal-2', 'x': 12.24, 'y': -2.17, 'yaw': np.pi / 2.0, 'width_m': 1.602,
        'frame_id': 'map', 'tracking_status': 'confirmed',
        'frame_outline_3d': [
            [11.439, -2.17, 0.0], [11.439, -2.17, 2.2],
            [13.041, -2.17, 2.2], [13.041, -2.17, 0.0],
        ],
    }
    # Current-frame frontal measured jambs sitting on the true doorposts (x=12.00, y=-2.00)
    frontal_live_door = {
        'id': 'portal-2', 'x': 12.00, 'y': -2.00, 'yaw': np.pi / 2.0, 'width_m': 1.602,
        'frame_id': 'map', 'source': 'opencv_rgbd_edges', 'component': 'clear_aperture',
        'bbox': [0.381, 0.300, 0.694, 0.808],
        'frame_outline_3d': [
            [11.199, -2.00, 0.0], [11.199, -2.00, 2.2],
            [12.801, -2.00, 2.2], [12.801, -2.00, 0.0],
        ],
    }
    rays_open = _raycast_room105_hokuyo(blocked_obstacle=False)
    # Confirm the exact Round 5 failure mode: shifted oblique_portal hits the right doorpost in LiDAR!
    assert lidar_doorway_pass_through(oblique_portal, pose, rays_open)['status'] == 'blocked_barrier'
    assert lidar_doorway_pass_through(frontal_live_door, pose, rays_open)['status'] == 'clear_pass_through'

    open_ev = {
        'source': 'frontal_rgbd_vlm', 'door_id': 'portal-2', 'portal_id': 'portal-2',
        'frame_id': 'map', 'map_id': 'map-r5', 'generation': 1, 'stamp_s': 165.59,
        'received_at': now - 2.0, 'recorded_monotonic': now - 2.0,
        'camera_range_m': 2.014, 'distance_m': 1.86, 'standoff_m': 1.85, 'incidence_deg': 3.6,
        'candidate': 'door', 'leaf_state': 'open', 'state': 'open', 'visual_state': 'open',
        'passage_class': 'open_passage', 'status': 'open_confirmed', 'clear_ratio': 0.9697,
        'blocking_surface_measured': False, 'glass_cues_visible': False,
        'floor_continues_unbroken': True, 'interior_clearly_visible': True,
        'open_visual_confirmed': True, 'portal_confirmed': True,
    }
    # Opposite-corridor closed glass door (Room 102 at y=+2.30, behind wheelchair) must NEVER block Room 105!
    opposite_glass_room102 = {
        'id': 'closed-door-room102', 'frame_id': 'map', 'observed_portal_id': 'portal-15',
        'position': [12.0, 2.30, 1.1], 'state': 'glass_hypothesis', 'kind': 'glass_sliding',
        'source': 'vlm_with_rgbd_surface_support', 'semantic_age_s': 5.0, 'age_s': 5.0,
        'stamp_s': 155.0, 'capture_pose': {'x': 12.0, 'y': 0.3, 'yaw': np.pi / 2.0},
    }
    pkt_open = _raycast_room105_rgbd(blocked_leaf=False)
    node = SimpleNamespace(
        lock=threading.RLock(), motion_epoch=3, stop_requested=False,
        scan_times={'front': now}, safety_rays={'front': rays_open},
    )
    preview = {
        'received_at': now - 0.1, 'capture_pose': list(pose),
        'doors': [frontal_live_door], 'door_candidates': [],
    }
    mapping = SimpleNamespace(
        lock=threading.RLock(), fixed_frame='map', suspended=False, generation=1,
        store=SimpleNamespace(manifest={'map_id': 'map-r5'}),
        memory=SimpleNamespace(lock=threading.RLock(), latest_pose=tuple(pose), portals=[oblique_portal]),
        detection_preview=preview, detection_frames=deque([preview], maxlen=8),
        closed_doors=SimpleNamespace(snapshot=lambda _p=None: [opposite_glass_room102]),
        slam_poses={}, packet=pkt_open, node=node,
        door_opening_evidence={'portal-2': open_ev},
        get_opening_evidence=lambda d, now=None: open_ev if (isinstance(d, dict) and d.get('id') == 'portal-2') else None,
    )
    snapshot = {
        'frame_id': 'map', 'sensor_age_s': 0.1,
        'persistence': {'map_id': 'map-r5', 'localization': 'slam_live'},
        'semantic_memory': {'last_visit_pose': pose, 'portals': [oblique_portal]},
        'closed_doors': [opposite_glass_room102],
        'door_opening_evidence': {'portal-2': open_ev},
    }

    # 1. Room 105 open_confirmed MUST confirm open_measured (both via direct call & current_door_observations),
    #    never falsely flipping to closed_hypothesis!
    verdict_open = confirm_real_sensor_opening(mapping, snapshot, oblique_portal, packet=pkt_open, node=node, now=now)
    assert verdict_open['confirmed'] is True
    assert verdict_open['state'] == 'open_measured'
    assert verdict_open['aperture_source'] == 'frontal_rgbd_lidar_vlm'
    obs = current_door_observations(mapping, snapshot)
    assert len(obs) == 1
    assert obs[0]['id'] == 'portal-2'
    assert obs[0]['state'] == 'open_measured'
    assert obs[0]['opening_confirmed'] is True

    # 2. A real closed solid door / obstacle on Room 105 MUST STILL fail closed as closed_hypothesis WITH 'kind'!
    pkt_blocked = _raycast_room105_rgbd(blocked_leaf=True)
    rays_blocked = _raycast_room105_hokuyo(blocked_obstacle=True)
    node.safety_rays = {'front': rays_blocked}
    mapping.packet = pkt_blocked
    v_closed = confirm_real_sensor_opening(mapping, snapshot, oblique_portal, packet=pkt_blocked, node=node, now=now)
    assert v_closed['confirmed'] is False
    assert v_closed['state'] == 'closed_hypothesis'
    obs_closed = current_door_observations(mapping, snapshot)
    assert len(obs_closed) == 1
    assert obs_closed[0]['state'] == 'closed_hypothesis'
    assert obs_closed[0]['kind'] == 'unknown'

    # 3. Same-side active closed glass door on portal-2 MUST STILL fail closed as glass_sliding!
    node.safety_rays = {'front': rays_open}
    mapping.packet = pkt_open
    same_side_glass = {
        **opposite_glass_room102, 'id': 'closed-door-same-side',
        'observed_portal_id': 'portal-2', 'position': [12.0, -2.0, 1.1],
    }
    snap_glass = {**snapshot, 'closed_doors': [same_side_glass]}
    assert _has_overlapping_closed_or_glass_cue(oblique_portal, snap_glass)[0] is True
    v_glass = confirm_real_sensor_opening(mapping, snap_glass, oblique_portal, packet=pkt_open, node=node, now=now)
    assert v_glass['confirmed'] is False
    assert v_glass['state'] == 'closed_hypothesis'
    assert v_glass.get('glass_barrier_detected') is True

    # 4. A historical closed record explicitly superseded by newer frontal_rgbd_vlm open_confirmed evidence
    #    on the same map/frame does NOT falsely veto an open doorway; if a newer closed observation arrives
    #    (door.stamp_s > open_ev.stamp_s), it immediately vetoes fail-closed again!
    superseded_rec = {**same_side_glass, 'stamp_s': 140.0, 'opening_evidence': open_ev}
    assert _has_overlapping_closed_or_glass_cue(oblique_portal, {**snapshot, 'closed_doors': [superseded_rec]})[0] is False
    newer_closed_rec = {**same_side_glass, 'stamp_s': 170.0, 'opening_evidence': open_ev}
    assert _has_overlapping_closed_or_glass_cue(oblique_portal, {**snapshot, 'closed_doors': [newer_closed_rec]})[0] is True


def test_wave1_g0_isolated_cv_worker_releases_gil_and_clean_shutdown():
    """G0: IsolatedCVWorker runs DoorVision + YOLOX + JPEG in a separate PID without stalling parent timers."""
    import os
    from nara_detection_preview import IsolatedCVWorker

    worker = IsolatedCVWorker(timeout_s=12.0)
    try:
        pong = worker.ping(timeout_s=8.0)
        assert pong['ok'] is True
        assert isinstance(pong['pid'], int) and pong['pid'] != os.getpid()

        # Prepare a realistic 640x480 RGB-D packet.
        rgb = np.full((480, 640, 3), 140, dtype=np.uint8)
        rgb[100:420, 180:205] = [40, 60, 75]
        rgb[100:420, 435:460] = [40, 60, 75]
        rgb[90:112, 180:460] = [40, 60, 75]
        depth = np.full((480, 640), 2.5, dtype=np.float32)
        depth[112:420, 205:435] = 6.0
        k = np.array([[224.0, 0.0, 320.0], [0.0, 224.0, 240.0], [0.0, 0.0, 1.0]], dtype=float)
        tf = np.array([[0.0, 0.0, 1.0, 0.0], [-1.0, 0.0, 0.0, 0.0], [0.0, -1.0, 0.0, 1.4], [0.0, 0.0, 0.0, 1.0]])

        # Measure real parent-process 20 ms control-loop heartbeat jitter while the child runs full CV + YOLOX.
        stop_evt = threading.Event()
        gaps_ms = []

        def _heartbeat():
            prev = time.monotonic()
            while not stop_evt.is_set():
                time.sleep(0.02)
                now = time.monotonic()
                gaps_ms.append((now - prev) * 1000.0)
                prev = now

        hb = threading.Thread(target=_heartbeat, daemon=True)
        hb.start()
        try:
            yolox_model = Path(__file__).resolve().parents[1] / 'models' / 'yolox_s.onnx'
            reply = worker.detect_frame(
                rgb, depth, k, tf, 42.0,
                run_objects=yolox_model.is_file(),
                run_ramps=True,
                want_raw_jpeg=True,
                object_threshold=0.38,
                yolox_path=str(yolox_model) if yolox_model.is_file() else None,
            )
            assert reply['ok'] is True
            assert isinstance(reply['doors'], list)
            if yolox_model.is_file():
                assert isinstance(reply['objects'], list)
            assert reply['raw_jpeg'] and reply['raw_jpeg'].startswith(b'\xff\xd8')
            jpeg = worker.annotate_cached(42.0, reply['doors'], reply['objects'] or [], reply['visual_candidates'])
            assert jpeg and jpeg.startswith(b'\xff\xd8')
        finally:
            stop_evt.set()
            hb.join(timeout=1.0)

        assert gaps_ms, 'Heartbeat thread must have sampled while worker ran'
        # Parent GIL stayed free: max 20 ms tick gap must remain well below the 150 ms p99 gate.
        assert max(gaps_ms) < 150.0, f'Parent heartbeat stalled during isolated CV call: max={max(gaps_ms):.1f} ms'
    finally:
        worker.close()
    assert worker.pid is None


def test_wave1_g1_yolox_preview_landmarks_and_cooccurrence_room_labeling(monkeypatch):
    """G1: ObjectPreviewDetector uses OpenCV YOLOX without PyTorch, filters doorframe FPs, exposes fresh landmarks, and auto-labels rooms."""
    from backend.agent.context import destination_landmarks
    from backend.agent.navigation_goals import places
    from nara_detection_preview import ObjectPreviewDetector, filter_doorframe_false_objects
    from nara_semantic_memory import ROOM_NAMES, infer_room_from_labels
    from nara_visit_memory import VisitMemory

    # 1. With PyTorch preview disabled (NARA_OBJECT_YOLO_WEIGHTS=''), OpenCV YOLOX activates automatically.
    monkeypatch.delenv('NARA_OBJECT_YOLO_WEIGHTS', raising=False)
    monkeypatch.delenv('NARA_PREVIEW_OBJECT_BACKEND', raising=False)
    monkeypatch.delenv('NARA_PREVIEW_DETECTOR_THRESHOLD', raising=False)
    monkeypatch.delenv('NARA_DETECTOR_THRESHOLD', raising=False)
    yolox_model = Path(__file__).resolve().parents[1] / 'models' / 'yolox_s.onnx'
    if yolox_model.is_file():
        preview_det = ObjectPreviewDetector()
        assert preview_det.backend == 'opencv_dnn_yolox'
        assert preview_det.model is not None
        assert preview_det.model_name == 'yolox_s_coco'
        assert preview_det._yolox.threshold == pytest.approx(0.38)

    # 2. Doorframe-overlap filter suppresses low-confidence doorpost 'geladeira' while keeping real kitchen fridge & furniture.
    door_boxes = [{'bbox': [0.02, 0.08, 0.30, 0.86]}]
    filtered = filter_doorframe_false_objects(
        [
            {'label': 'geladeira', 'confidence': 0.48, 'bbox': [0.01, 0.06, 0.31, 0.85]},
            {'label': 'geladeira', 'confidence': 0.52, 'bbox': [0.65, 0.15, 0.90, 0.88]},
            {'label': 'mesa', 'confidence': 0.44, 'bbox': [0.35, 0.55, 0.72, 0.88]},
            {'label': 'pessoa', 'confidence': 0.42, 'bbox': [0.05, 0.15, 0.28, 0.85], 'dynamic': True},
        ],
        doors=door_boxes,
    )
    assert [(o['label'], o['confidence']) for o in filtered] == [
        ('geladeira', 0.52),
        ('mesa', 0.44),
        ('pessoa', 0.42),
    ]

    # 3. destination_landmarks() exposes fresh current-visit detector_proposal table & segmented sofa, while still rejecting stale/unmeasured.
    now_t = 50.0
    frame_ok = {
        'id': 'view-7', 'visit_id': 'visit-2', 'region_id': 'region-2',
        'stamp_s': 49.0, 'visit_time': 49.0, 'analysis_status': 'detector_only',
        'object_ids': ['obj-table', 'obj-sofa', 'obj-no-surf'],
    }
    snap = {
        'frame_id': 'map', 'sensor_age_s': 0.1,
        'persistence': {'localization': 'slam_live', 'map_id': 'map-g1'},
        'semantic_memory': {
            'active_region': 'region-2', 'last_visit_stamp': now_t,
            'last_visit_pose': [1.0, -5.0, 0.0],
            'visits': [{'id': 'visit-2', 'region_id': 'region-2', 'start_s': 40.0}],
            'keyframes': [frame_ok],
        },
        'objects': [
            {
                'id': 'obj-table', 'label': 'mesa', 'semantic_status': 'detector_proposal',
                'affordance': 'table_approach', 'frame_id': 'map', 'region_id': 'region-2',
                'place_association': 'nearby_observed_floor', 'evidence_keyframe_id': 'view-7',
                'table_surface_evidence': [{'source': 'registered_rgbd_horizontal_plane', 'stamp_s': 49.0}],
            },
            {
                'id': 'obj-sofa', 'label': 'sofá', 'semantic_status': 'detector_proposal',
                'affordance': 'landmark', 'geometry_status': 'rgbd_segmented_surface',
                'frame_id': 'map', 'region_id': 'region-2',
                'place_association': 'nearby_observed_floor', 'evidence_keyframe_id': 'view-7',
                'instance_evidence': [{'stamp_s': 49.0, 'position': [2.5, -5.0, 0.5]}],
            },
            {
                'id': 'obj-no-surf', 'label': 'cadeira', 'semantic_status': 'detector_proposal',
                'affordance': 'landmark', 'geometry_status': 'rgbd_measured',
                'frame_id': 'map', 'region_id': 'region-2',
                'place_association': 'nearby_observed_floor', 'evidence_keyframe_id': 'view-7',
                'instance_evidence': [],
            },
        ],
    }
    lms = destination_landmarks(snap)
    assert [o['id'] for o in lms] == ['obj-table', 'obj-sofa']

    # 4. Deterministic co-occurrence room auto-labeling classifies functional spaces and leaves bare ('mesa','cadeira') ambiguous.
    assert infer_room_from_labels(['mesa', 'cadeira']) is None
    assert infer_room_from_labels(['sofá', 'mesa', 'planta']) == 'sala_de_convivencia'
    assert infer_room_from_labels(['mesa', 'cadeira', 'planta']) == 'sala_de_convivencia'
    assert infer_room_from_labels(['geladeira', 'pia', 'bancada']) == 'cozinha'
    assert infer_room_from_labels(['rampa', 'corrimão']) == 'sala_da_rampa'
    assert infer_room_from_labels(['lousa', 'carteira', 'cadeira']) == 'sala_de_aula'
    assert infer_room_from_labels(['bancada', 'servidor', 'monitor']) == 'laboratorio'
    assert infer_room_from_labels(['vaso sanitário', 'pia']) == 'banheiro'

    mem = VisitMemory()
    mem.add(
        {'x': 2.0, 'y': -5.0, 'yaw': 0.0, 'frame_id': 'map', 'stamp_s': 10.0},
        {
            'room_type': 'desconhecido',
            'description': 'Hipóteses do detector nesta vista: mesa, cadeira, sofá, planta.',
            'visible_labels': ['mesa', 'cadeira', 'sofá', 'planta'],
            'analysis_status': 'detector_only',
        },
        [], '', 'yolox_s_coco', 10.0,
    )
    mem_snap = {'semantic_memory': mem.snapshot()}
    found_places = places(mem_snap)
    assert len(found_places) == 1
    assert found_places[0]['room_type'] == 'sala_de_convivencia'
    assert found_places[0]['name'] == ROOM_NAMES['sala_de_convivencia']
    assert found_places[0]['summary_evidence_sufficient'] is True
    assert 'área de descanso' in found_places[0].get('aliases', [])


def test_wave1_g2a_door_camera_view_deduplicates_room102_frame_and_leaf():
    """G2a: door_camera_view emits ONE door (never '2 portas · 2 fechadas') for a closed door frame+leaf pair, preserving ambiguous overlaps."""
    from backend.agent.context import current_door_geometry, current_door_observations
    from nara_detection_preview import door_camera_view

    now_t = time.monotonic()
    pose = [12.0, 0.56, np.pi / 2.0]

    # Case 1: Measured portal-15 in doors + overlapping closed glass leaf in door_candidates -> 1 entry in door_camera_view!
    portal_15 = {
        'id': 'portal-15', 'frame_id': 'map', 'x': 12.0, 'y': 2.0, 'yaw': -np.pi / 2.0,
        'width_m': 1.60, 'tracking_status': 'confirmed', 'bbox': [0.24, 0.16, 0.76, 0.88],
        'component': 'clear_aperture', 'source': 'opencv_rgbd_edges', 'state': 'unknown',
    }
    leaf_glass = {
        'id': 'closed-door-r102', 'frame_id': 'map', 'bbox': [0.28, 0.24, 0.72, 0.82],
        'component': 'door_leaf', 'source': 'current_rgbd_closed_door_projection',
        'state': 'glass_hypothesis', 'glass_hypothesis': True, 'current_depth_verified': True,
    }
    closed_rec = {
        'id': 'closed-door-r102', 'frame_id': 'map', 'position': [12.0, 2.15, 1.1],
        'state': 'glass_hypothesis', 'kind': 'glass_sliding', 'glass_hypothesis': True,
        'source': 'vlm_with_rgbd_surface_support', 'semantic_age_s': 1.5, 'age_s': 1.5,
        'capture_pose': {'x': pose[0], 'y': pose[1], 'yaw': pose[2]},
    }
    frame1 = {'received_at': now_t, 'capture_pose': pose, 'doors': [portal_15], 'door_candidates': [leaf_glass]}
    mapping1 = SimpleNamespace(
        lock=threading.RLock(), fixed_frame='map', suspended=False, generation=1,
        store=SimpleNamespace(manifest={'map_id': 'map-g2a'}),
        packet=None, slam_poses={},
        memory=SimpleNamespace(lock=threading.RLock(), latest_pose=tuple(pose), portals=[portal_15]),
        detection_preview=frame1, detection_frames=deque([frame1], maxlen=8),
        closed_doors=SimpleNamespace(snapshot=lambda _p=None: [closed_rec]),
    )
    view1 = door_camera_view(mapping1, now_t + 0.05)
    assert len(view1['doors']) == 1 and len(view1['door_candidates']) == 0
    assert view1['doors'][0]['id'] == 'portal-15'
    assert view1['doors'][0]['opening_status'] == 'closed_or_glass'
    assert view1['doors'][0]['closed_leaf_id'] == 'closed-door-r102'
    assert view1['doors'][0].get('glass_detected') is True
    snap1 = {
        'frame_id': 'map', 'sensor_age_s': 0.1,
        'persistence': {'map_id': 'map-g2a', 'localization': 'slam_live'},
        'semantic_memory': {'last_visit_pose': pose, 'portals': [portal_15]},
        'closed_doors': [closed_rec],
    }
    obs1 = current_door_observations(mapping1, snap1)
    assert len(obs1) == 1
    assert obs1[0]['state'] == 'closed_hypothesis'
    geom1 = current_door_geometry(mapping1, snap1, 'closed-door-r102')
    assert geom1 is not None and geom1['portal_id'] == 'portal-15'

    # Case 2: Unmeasured door_frame candidate + overlapping closed leaf -> 1 entry in door_candidates!
    jamb_cand = {
        'id': 'jamb-r102', 'frame_id': 'map', 'x': 12.0, 'y': 2.0, 'yaw': -np.pi / 2.0,
        'bbox': [0.24, 0.16, 0.76, 0.88], 'component': 'door_frame',
        'frame_geometry_status': 'jamb_depth_measured', 'state': 'unknown',
    }
    frame2 = {'received_at': now_t, 'capture_pose': pose, 'doors': [], 'door_candidates': [jamb_cand, leaf_glass]}
    mapping2 = SimpleNamespace(
        lock=threading.RLock(), fixed_frame='map', suspended=False, generation=1,
        store=SimpleNamespace(manifest={'map_id': 'map-g2a'}),
        packet=None, slam_poses={},
        memory=SimpleNamespace(lock=threading.RLock(), latest_pose=tuple(pose), portals=[]),
        detection_preview=frame2, detection_frames=deque([frame2], maxlen=8),
        closed_doors=SimpleNamespace(snapshot=lambda _p=None: [closed_rec]),
    )
    view2 = door_camera_view(mapping2, now_t + 0.05)
    assert len(view2['doors']) == 0 and len(view2['door_candidates']) == 1
    assert view2['door_candidates'][0]['id'] == 'closed-door-r102'
    assert 'x' not in view2['door_candidates'][0]
    assert view2['door_candidates'][0]['paired_frame_geometry']['x'] == pytest.approx(12.0)

    # Case 3: Ambiguous 2 overlapping frames + 1 leaf MUST NOT merge (keeps all 3!).
    jamb_ambig = {**jamb_cand, 'id': 'jamb-other', 'x': 12.5}
    frame3 = {'received_at': now_t, 'capture_pose': pose, 'doors': [], 'door_candidates': [jamb_cand, jamb_ambig, leaf_glass]}
    mapping3 = SimpleNamespace(
        lock=threading.RLock(), fixed_frame='map', suspended=False, generation=1,
        store=SimpleNamespace(manifest={'map_id': 'map-g2a'}),
        packet=None, slam_poses={},
        memory=SimpleNamespace(lock=threading.RLock(), latest_pose=tuple(pose), portals=[]),
        detection_preview=frame3, detection_frames=deque([frame3], maxlen=8),
        closed_doors=SimpleNamespace(snapshot=lambda _p=None: [closed_rec]),
    )
    view3 = door_camera_view(mapping3, now_t + 0.05)
    assert len(view3['door_candidates']) == 3

    # Case 4: Tiny distant doorway seen through a huge foreground frame MUST NOT merge (area_ratio < 0.35)!
    huge_frame = {**portal_15, 'id': 'portal-near', 'bbox': [0.05, 0.05, 0.90, 0.95]}
    tiny_leaf = {**leaf_glass, 'id': 'closed-door-far', 'bbox': [0.40, 0.40, 0.52, 0.62]}
    frame4 = {'received_at': now_t, 'capture_pose': pose, 'doors': [huge_frame], 'door_candidates': [tiny_leaf]}
    mapping4 = SimpleNamespace(
        lock=threading.RLock(), fixed_frame='map', suspended=False, generation=1,
        store=SimpleNamespace(manifest={'map_id': 'map-g2a'}),
        packet=None, slam_poses={},
        memory=SimpleNamespace(lock=threading.RLock(), latest_pose=tuple(pose), portals=[huge_frame]),
        detection_preview=frame4, detection_frames=deque([frame4], maxlen=8),
        closed_doors=SimpleNamespace(snapshot=lambda _p=None: []),
    )
    view4 = door_camera_view(mapping4, now_t + 0.05)
    assert len(view4['doors']) == 1 and len(view4['door_candidates']) == 1


def test_wave2_g0_cv_worker_no_inprocess_fallback_and_bg_vlm_nav_deferral(monkeypatch):
    """G0 Wave 2: IsolatedCVWorker never runs heavy CV in-process on busy/error and defers bg VLM/summary while nav is active."""
    from nara_detection_preview import IsolatedCVWorker, ObjectPreviewDetector
    from nara_door_vision import DoorVisionDetector
    from nara_perception_events import PerceptionEvents
    from nara_rgbd_mapping import MappingService

    worker = IsolatedCVWorker()
    assert worker._timeout_s >= 15.0
    assert worker._cold_timeout_s >= 25.0
    assert worker.is_busy() is False
    assert worker.respawns == 0

    # 1. When cv_worker is busy or times out, _detect_doors MUST return early without calling in-process detectors.
    svc = MappingService.__new__(MappingService)
    svc.lock = threading.RLock()
    svc.suspended = False
    svc.generation = 1
    svc.fixed_frame = 'map'
    svc.status = {}
    svc.slam_poses = {}
    svc.detection_preview = None
    svc.detection_frames = deque(maxlen=4)
    svc.persistence_status = {'localization': 'slam_live'}
    svc.door_detector = DoorVisionDetector()
    svc.object_preview_detector = ObjectPreviewDetector()
    svc.memory = SimpleNamespace(lock=threading.RLock(), portals=[])
    svc.closed_doors = SimpleNamespace(add=Mock(), track=Mock(), projected_preview=Mock(return_value=[]))
    svc.node = SimpleNamespace(navigation=SimpleNamespace(lock=threading.RLock(), status='idle', active=False, events=[]))
    svc._cv_process_worker = SimpleNamespace(
        is_busy=lambda: True,
        detect_frame=Mock(side_effect=AssertionError('must not invoke while busy')),
        respawns=0,
        pid=12345,
    )
    pkt = (np.zeros((64, 64, 3), np.uint8), np.ones((64, 64), np.float32) * 2.0, np.eye(3), np.eye(4), 1.0, time.monotonic())
    cap = {'x': 0.0, 'y': 0.0, 'yaw': 0.0, 'frame_id': 'map', 'stamp_s': 1.0}
    with patch.object(DoorVisionDetector, 'detect', side_effect=AssertionError('must NEVER fall back in-process')):
        svc._detect_doors(pkt, cap, svc.memory, 1)
        # Also test timeout error path (is_busy=False, detect_frame raises TimeoutError):
        svc._cv_process_worker = SimpleNamespace(
            is_busy=lambda: False,
            detect_frame=Mock(side_effect=TimeoutError('busy cpu')),
            respawns=1,
            pid=None,
        )
        svc._detect_doors(pkt, cap, svc.memory, 1)
    assert svc.status['door_detector']['isolated_worker'] is True
    assert 'busy cpu' in svc.status['door_detector']['worker_error']

    # 2. Active Nav2 navigation strictly defers _schedule_summary and background room_inspection (keeping requested_door eligible).
    monkeypatch.setenv('NARA_AI_ENABLED', '1')
    svc.node = SimpleNamespace(
        navigation=SimpleNamespace(lock=threading.RLock(), status='navigating', active=True, events=[]),
        chat_in_flight=False,
    )
    svc.future = None
    svc.vlm_retry_after = 0.0
    svc.summary_future = None
    svc.summary_worker = SimpleNamespace(submit=Mock())
    svc.pending_room_entries = deque()
    svc.events = PerceptionEvents()
    svc.map = SimpleNamespace()
    assert svc._schedule_summary({'id': 'region-1'}, svc.memory, 1) is False
    svc.summary_worker.submit.assert_not_called()
    # Queue a background room_inspection while nav is active -> must stay queued (NOT dispatched to VLM)!
    svc.events.submit('room_inspection', 'r1:1.0', 'region-1', (pkt, cap, 1, svc.map, svc.memory))
    svc.worker = SimpleNamespace(submit=Mock())
    svc._dispatch_perception_event()
    svc.worker.submit.assert_not_called()
    assert svc.events.has_pending({'room_inspection'}) is True


def test_wave2_g1_ego_body_mask_indoor_ontology_room_voting_and_wide_sofa_association():
    """G1 Wave 2: Ego-body footrest mask, outdoor COCO filter, lounge vs toilet room voting, wide sofa floor association."""
    from backend.agent.context import destination_landmarks
    from nara_detection_preview import (
        filter_doorframe_false_objects,
        is_wheelchair_ego_body_bbox,
        proposal_has_valid_object_elevation,
    )
    from nara_object_detector import is_indoor_assistive_label
    from nara_place_geometry import object_place_label
    from nara_semantic_memory import infer_room_from_labels

    # 1. Exact Round 7 bottom-center footrest boxes are rejected EVEN with NaN/clipped depth!
    nan_depth = np.full((480, 640), np.nan, dtype=np.float32)
    k = np.array([[224.0, 0.0, 320.0], [0.0, 224.0, 240.0], [0.0, 0.0, 1.0]], dtype=float)
    tf = np.array([[0.0, 0.0, 1.0, 0.0], [-1.0, 0.0, 0.0, 0.0], [0.0, -1.0, 0.0, 1.4], [0.0, 0.0, 0.0, 1.0]])
    for footrest_box in ([0.42, 0.93, 0.58, 1.0], [0.29, 0.88, 0.43, 1.0], [0.10, 0.80, 0.30, 0.92]):
        assert is_wheelchair_ego_body_bbox(footrest_box, depth=nan_depth) is True
        assert proposal_has_valid_object_elevation(footrest_box, nan_depth, k, tf) is False
    # Lower-30% close-range (< 0.92 m) wheelchair lap/chassis box is rejected; real mid-frame furniture at 2.2 m passes.
    near_depth = np.full((480, 640), 0.72, dtype=np.float32)
    assert is_wheelchair_ego_body_bbox([0.20, 0.68, 0.50, 0.86], depth=near_depth) is True
    far_depth = np.full((480, 640), 2.20, dtype=np.float32)
    assert is_wheelchair_ego_body_bbox([0.32, 0.53, 0.39, 0.71], depth=far_depth) is False
    assert proposal_has_valid_object_elevation([0.32, 0.53, 0.39, 0.71], far_depth, k, tf) is True

    # 2. Indoor assistive ontology rejects impossible outdoor COCO classes while preserving indoor furniture/people.
    for outdoor in ('avião', 'airplane', 'semáforo', 'traffic_light', 'hidrante', 'barco', 'ônibus', 'girafa', 'frisbee', 'carro'):
        assert is_indoor_assistive_label(outdoor) is False
    for indoor in ('mesa', 'cadeira', 'sofá', 'banco', 'planta', 'vaso', 'pessoa', 'geladeira', 'pia', 'vaso sanitário', 'monitor'):
        assert is_indoor_assistive_label(indoor) is True
    cleaned = filter_doorframe_false_objects([
        {'label': 'avião', 'class_name': 'airplane', 'confidence': 0.55, 'bbox': [0.85, 0.60, 0.98, 0.75]},
        {'label': 'semáforo', 'class_name': 'traffic_light', 'confidence': 0.72, 'bbox': [0.47, 0.48, 0.52, 0.60]},
        {'label': 'vaso sanitário', 'class_name': 'toilet', 'confidence': 0.67, 'bbox': [0.42, 0.93, 0.58, 1.0]},
        {'label': 'cadeira', 'class_name': 'chair', 'confidence': 0.88, 'bbox': [0.32, 0.53, 0.39, 0.71]},
        {'label': 'sofá', 'class_name': 'couch', 'confidence': 0.54, 'bbox': [0.15, 0.45, 0.65, 0.78]},
    ], depth=far_depth)
    assert [o['label'] for o in cleaned] == ['cadeira', 'sofá']

    # 3. Isolated 'vaso sanitário' NEVER overrides furnished lounge into 'banheiro'; real bathroom STILL classifies as 'banheiro'.
    assert infer_room_from_labels(['cadeira', 'planta', 'mesa', 'banco', 'vaso sanitário', 'TV'], view_count=10) == 'sala_de_convivencia'
    assert infer_room_from_labels(['vaso sanitário', 'pia'], view_count=1) == 'banheiro'
    assert infer_room_from_labels(['vaso sanitário'], view_count=2) == 'banheiro'

    # 4. Wide sofa/table centroid 0.95 m inside occupied cells resolves to observed room floor along camera ray.
    labels_grid = np.zeros((100, 100), dtype=np.int32)
    labels_grid[20:80, 40:80] = 2  # Free floor at x in [2.0, 4.0]
    meta = {'origin': [0.0, 0.0], 'resolution': 0.05}
    # Sofa centroid at x=1.10 (0.90 m inside occupied wall/sofa zone), camera at x=3.20 facing sofa:
    assert object_place_label(labels_grid, meta, (1.10, 2.50), {'x': 3.20, 'y': 2.50}) == 2

    # 5. destination_landmarks allows seating-family synonym drift ('banco'/'sofá') while keeping table conflicts rejected.
    frame_ok = {
        'id': 'view-9', 'visit_id': 'visit-2', 'region_id': 'region-2',
        'stamp_s': 20.0, 'visit_time': 20.0, 'analysis_status': 'done',
        'object_ids': ['sofa-1', 'table-bad'],
    }
    snap = {
        'frame_id': 'map', 'sensor_age_s': 0.1,
        'persistence': {'localization': 'slam_live', 'map_id': 'map-g1'},
        'semantic_memory': {
            'active_region': 'region-2', 'last_visit_stamp': 22.0,
            'last_visit_pose': [0.0, -5.0, np.pi],
            'visits': [{'id': 'visit-2', 'region_id': 'region-2', 'start_s': 15.0}],
            'keyframes': [frame_ok],
        },
        'objects': [
            {
                'id': 'sofa-1', 'label': 'banco', 'label_aliases': ['banco', 'sofá'],
                'label_conflict': True, 'semantic_status': 'vlm_proposal',
                'affordance': 'landmark', 'geometry_status': 'rgbd_segmented_surface',
                'frame_id': 'map', 'region_id': 'region-2', 'place_association': 'nearby_observed_floor',
                'evidence_keyframe_id': 'view-9',
                'instance_evidence': [{'stamp_s': 20.0, 'position': [-2.6, -4.9, 0.45]}],
            },
            {
                'id': 'table-bad', 'label': 'mesa', 'label_aliases': ['mesa', 'armário'],
                'label_conflict': True, 'semantic_status': 'vlm_proposal',
                'affordance': 'table_approach', 'frame_id': 'map', 'region_id': 'region-2',
                'place_association': 'nearby_observed_floor', 'evidence_keyframe_id': 'view-9',
                'table_surface_evidence': [{'source': 'registered_rgbd_horizontal_plane', 'stamp_s': 20.0}],
            },
        ],
    }
    assert [o['id'] for o in destination_landmarks(snap)] == ['sofa-1']


def test_wave2_g1_g2_slam_drift_portal_cluster_and_provisional_jamb_open_confirmed():
    """G1/G2 Wave 2: Tight SLAM-drift portal cluster binds canonically (not stranded jamb-*) & open_confirmed jamb-* verifies via 3 real sensors."""
    from backend.agent.context import current_door_observations
    from nara_detection_preview import bind_door_ids
    from nara_place_geometry import canonical_portal_cluster

    # 1. Exact Round 7 Room 104 SLAM-drift duplicate portals (14 cm apart) -> canonicalizes to portal-1 (39 obs)!
    p1 = {'id': 'portal-1', 'frame_id': 'map', 'x': -0.35, 'y': -1.58, 'yaw': -np.pi / 2,
          'width_m': 1.64, 'tracking_status': 'confirmed', 'observation_stamps': [float(i) for i in range(39)]}
    p2 = {'id': 'portal-2', 'frame_id': 'map', 'x': -0.46, 'y': -1.49, 'yaw': -np.pi / 2,
          'width_m': 1.62, 'tracking_status': 'confirmed', 'observation_stamps': [1.0, 2.0, 3.0, 4.0]}
    live_r104 = {'x': -0.25, 'y': -1.48, 'yaw': -np.pi / 2, 'width_m': 1.61, 'frame_id': 'map',
                 'component': 'clear_aperture', 'source': 'opencv_rgbd_edges', 'bbox': [0.35, 0.29, 0.67, 0.87]}
    assert canonical_portal_cluster(live_r104, [p1, p2])['id'] == 'portal-1'

    # Distinct doorways 1.5 m apart MUST remain ambiguous (None)!
    p_other = {**p1, 'id': 'portal-9', 'x': 1.15}
    assert canonical_portal_cluster(live_r104, [p1, p_other]) is None

    # Wave 3: bind_door_ids directly resolves confirmed multi-frame SLAM-drift duplicate portals
    # to the canonical portal-1 (unblocking Room 104/103 crossing & bind-portal), while
    # unconfirmed/0-stamp ambiguous portals remain jamb-* (preserving test_visible_door_regression).
    door_copy = dict(live_r104)
    bind_door_ids([door_copy], [], [], [p1, p2], 'map')
    assert door_copy['id'] == 'portal-1'

    ambig_copy = dict(live_r104)
    p1_zero = {k: v for k, v in p1.items() if k != 'observation_stamps'}
    p2_zero = {k: v for k, v in p2.items() if k != 'observation_stamps'}
    bind_door_ids([ambig_copy], [], [], [p1_zero, p2_zero], 'map')
    assert ambig_copy['id'].startswith('jamb-')

    # 2. Provisional jamb-* doorway with real-sensor frontal_rgbd_vlm open_confirmed + clear RGB-D + clear LiDAR -> open_measured!
    now_t = time.monotonic()
    pose = [0.0, 0.20, -np.pi / 2.0]
    h, w = 480, 640
    fx = fy = 224.07
    cx, cy = 320.0, 240.0
    k = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=float)
    r_cam_south = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, -1.0, 0.0]], dtype=float)
    # Wait: optical +Z -> map -Y (south), optical +X -> map -X (right when facing south), optical +Y -> map -Z (down).
    r_south = np.array([[-1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, -1.0, 0.0]], dtype=float)
    tf = np.eye(4, dtype=float)
    tf[:3, :3] = r_south
    tf[:3, 3] = [0.0, 0.20, 1.40]
    vv, uu = np.mgrid[:h, :w]
    rays_opt = np.stack([(uu - cx) / fx, (vv - cy) / fy, np.ones_like(uu, dtype=float)], axis=-1)
    rays_map = rays_opt @ r_south.T
    depth = np.full((h, w), 6.0, dtype=np.float32)
    # Wall at y = -1.50 with 1.60 m open doorway x in [-0.80, +0.80]
    denom = rays_map[..., 1]
    t_wall = np.where(denom < -1e-6, (-1.50 - 0.20) / np.where(denom < -1e-6, denom, -1.0), np.inf)
    wx = rays_map[..., 0] * np.where(np.isfinite(t_wall), t_wall, 0.0)
    wz = 1.40 + rays_map[..., 2] * np.where(np.isfinite(t_wall), t_wall, 0.0)
    is_wall = np.isfinite(t_wall) & (t_wall > 0.3) & ~((np.abs(wx) < 0.80) & (wz >= 0.0) & (wz <= 2.20))
    depth[is_wall] = (t_wall * rays_opt[..., 2])[is_wall]
    pkt = (np.zeros((h, w, 3), np.uint8), depth, k, tf, 50.0, now_t)

    # Clear Hokuyo LiDAR rays straight south through y = -1.50 doorway (robot faces -Y, so local +X is map -Y)
    angles = np.linspace(-np.pi / 3, np.pi / 3, 61)
    lidar_pts = np.column_stack((np.cos(angles) * 5.0, np.sin(angles) * 5.0))
    node = SimpleNamespace(
        lock=threading.RLock(),
        current_x=pose[0], current_y=pose[1], current_yaw=pose[2],
        last_scan_time=now_t,
        safety_rays={'front': lidar_pts},
    )
    jamb_door = {
        'id': 'jamb-b74ec7e2f48f', 'frame_id': 'map', 'x': 0.0, 'y': -1.50, 'yaw': -np.pi / 2.0,
        'width_m': 1.60, 'component': 'clear_aperture', 'source': 'opencv_rgbd_edges',
        'state': 'open_confirmed', 'opening_status': 'open_confirmed',
        'bbox': [0.30, 0.20, 0.70, 0.88],
    }
    open_ev = {
        'door_id': 'jamb-b74ec7e2f48f', 'source': 'frontal_rgbd_vlm', 'status': 'open_confirmed',
        'leaf_state': 'open', 'passage_class': 'open_passage', 'barrier_type': 'none_open_passage',
        'visual_state': 'open', 'candidate': 'door', 'blocking_surface_measured': False,
        'frame_id': 'map', 'map_id': 'map-w2', 'generation': 1,
        'received_at': now_t, 'recorded_monotonic': now_t, 'stamp_s': 50.0,
        'camera_range_m': 1.70, 'incidence_deg': 2.0,
    }
    frame_prev = {'received_at': now_t, 'capture_pose': pose, 'doors': [jamb_door], 'door_candidates': []}
    mapping = SimpleNamespace(
        lock=threading.RLock(), fixed_frame='map', suspended=False, generation=1,
        store=SimpleNamespace(manifest={'map_id': 'map-w2'}),
        packet=pkt, slam_poses={}, node=node,
        memory=SimpleNamespace(lock=threading.RLock(), latest_pose=tuple(pose), portals=[]),
        detection_preview=frame_prev, detection_frames=deque([frame_prev], maxlen=8),
        closed_doors=SimpleNamespace(snapshot=lambda _p=None: []),
        door_opening_evidence={'jamb-b74ec7e2f48f': open_ev},
        frontal_door_verdicts={'jamb-b74ec7e2f48f': open_ev},
        get_opening_evidence=lambda d, now=None: open_ev if d.get('id') == 'jamb-b74ec7e2f48f' else None,
    )
    snap = {
        'frame_id': 'map', 'sensor_age_s': 0.1,
        'persistence': {'map_id': 'map-w2', 'localization': 'slam_live'},
        'semantic_memory': {'last_visit_pose': pose, 'portals': []},
        'closed_doors': [],
        'door_opening_evidence': {'jamb-b74ec7e2f48f': open_ev},
    }
    obs = current_door_observations(mapping, snap)
    assert len(obs) == 1
    assert obs[0]['id'] == 'jamb-b74ec7e2f48f'
    assert obs[0]['state'] == 'open_measured'
    assert obs[0]['opening_confirmed'] is True
    assert obs[0]['portal_geometry_verified'] is True

    # 3. Exact Round 7 Room 104 SLAM-drift duplicate portals (portal-1 + portal-2 14 cm apart) + open_confirmed jamb-*
    #    canonically resolves to portal-1 AND verifies open_measured (unblocking cross_door)!
    p1_aligned = {**p1, 'x': -0.05, 'y': -1.52, 'width_m': 1.60}
    p2_aligned = {**p2, 'x': -0.14, 'y': -1.46, 'width_m': 1.58}
    mapping.memory = SimpleNamespace(lock=threading.RLock(), latest_pose=tuple(pose), portals=[p1_aligned, p2_aligned])
    snap_cluster = {**snap, 'semantic_memory': {'last_visit_pose': pose, 'portals': [p1_aligned, p2_aligned]}}
    obs_cluster = current_door_observations(mapping, snap_cluster)
    assert len(obs_cluster) == 1
    assert obs_cluster[0]['id'] == 'portal-1'
    assert obs_cluster[0]['state'] == 'open_measured'
    assert obs_cluster[0]['opening_confirmed'] is True
    assert obs_cluster[0]['portal_geometry_verified'] is True

    # 4. Narrow (< 0.80 m) provisional jamb-* MUST STILL fail closed (never open_measured)!
    narrow_jamb = {**jamb_door, 'width_m': 0.70}
    mapping.detection_preview = {'received_at': now_t, 'capture_pose': pose, 'doors': [narrow_jamb], 'door_candidates': []}
    mapping.detection_frames = deque([mapping.detection_preview], maxlen=8)
    obs_narrow = current_door_observations(mapping, snap)
    assert len(obs_narrow) == 1
    assert obs_narrow[0]['state'] != 'open_measured'


# ---------------------------------------------------------------------------
# Wave 3: Normal-axis SLAM-drift duplicate portals (48-54 cm), ndarray safety_rays,
# VLM num_ctx=2048 cap, observe() queueing, and Room 104 sofa landmark freshness
# ---------------------------------------------------------------------------

def test_wave3_normal_axis_slam_drift_cluster_binding_and_register_doors():
    """Exact Round 8 Room 104 (48 cm) and Room 103 (54 cm) SLAM-drift pairs canonicalize cleanly."""
    from nara_detection_preview import bind_door_ids
    from nara_place_geometry import canonical_portal_cluster, is_confirmed_slam_drift_cluster
    from nara_semantic_memory import SemanticMemory

    # Round 8 Stage 1 Room 104: portal-4 vs portal-6 (0.479 m normal drift, |dw|=0.019 m)
    p4 = {
        'id': 'portal-4', 'frame_id': 'map', 'kind': 'visual_rgbd_door',
        'x': -0.31, 'y': -1.51, 'yaw': 1.60, 'width_m': 1.641,
        'tracking_status': 'confirmed', 'observation_stamps': [float(i) for i in range(50)],
        'evidence_ids': ['view-1', 'view-2'],
    }
    p6 = {
        'id': 'portal-6', 'frame_id': 'map', 'kind': 'visual_rgbd_door',
        'x': -0.40, 'y': -1.04, 'yaw': 1.42, 'width_m': 1.622,
        'tracking_status': 'confirmed', 'observation_stamps': [float(i) for i in range(12)],
        'evidence_ids': ['view-3'],
    }
    # Round 8 Stage 2 Room 103: portal-11 vs portal-12 (0.535 m normal drift, |dw|=0.003 m)
    p11 = {
        'id': 'portal-11', 'frame_id': 'map', 'kind': 'visual_rgbd_door',
        'x': 17.64, 'y': 2.94, 'yaw': 1.71, 'width_m': 1.639,
        'tracking_status': 'confirmed', 'observation_stamps': [float(i) for i in range(7)],
    }
    p12 = {
        'id': 'portal-12', 'frame_id': 'map', 'kind': 'visual_rgbd_door',
        'x': 17.83, 'y': 3.44, 'yaw': 1.86, 'width_m': 1.636,
        'tracking_status': 'confirmed', 'observation_stamps': [float(i) for i in range(64)],
    }

    assert is_confirmed_slam_drift_cluster([p4, p6]) is True
    assert canonical_portal_cluster({'x': -0.35, 'y': -1.25}, [p4, p6])['id'] == 'portal-4'
    assert is_confirmed_slam_drift_cluster([p11, p12]) is True
    assert canonical_portal_cluster({'x': 17.75, 'y': 3.20}, [p11, p12])['id'] == 'portal-12'

    # Distinct lateral doorways (> 0.32 m along wall) or partial-leaf mismatch (|dw|=0.30) MUST stay ambiguous!
    lateral_pair = [
        {**p4, 'x': -0.31, 'y': -1.51, 'yaw': 1.5708},
        {**p6, 'x': -0.85, 'y': -1.51, 'yaw': 1.5708},  # 0.54 m lateral shift along wall
    ]
    assert is_confirmed_slam_drift_cluster(lateral_pair) is False
    assert canonical_portal_cluster({'x': -0.58, 'y': -1.51}, lateral_pair) is None

    partial_pair = [
        {**p4, 'observation_stamps': []},
        {**p6, 'width_m': 1.34, 'observation_stamps': []},
    ]
    assert is_confirmed_slam_drift_cluster(partial_pair) is False

    # bind_door_ids resolves live observation directly to portal-4 and portal-12 (NOT jamb-*)
    live_104 = {'x': -0.36, 'y': -1.26, 'yaw': 1.51, 'width_m': 1.63, 'source': 'opencv_rgbd_edges'}
    bind_door_ids([live_104], [], [], [p4, p6], 'map')
    assert live_104['id'] == 'portal-4'

    live_103 = {'x': 17.73, 'y': 3.20, 'yaw': 1.78, 'width_m': 1.64, 'source': 'opencv_rgbd_edges'}
    bind_door_ids([live_103], [], [], [p11, p12], 'map')
    assert live_103['id'] == 'portal-12'

    # SemanticMemory.register_doors updates portal-4 instead of dropping when portal-6 exists
    mem = SemanticMemory()
    mem.portals = [dict(p4, evidence_ids=['view-1']), dict(p6, evidence_ids=['view-3'])]
    reg = mem.register_doors(
        [{**live_104, 'kind': 'visual_rgbd_door', 'state': 'open'}],
        {'x': 0.1, 'y': -0.1, 'yaw': -1.6, 'frame_id': 'map', 'stamp_s': 600.0},
        'view-18',
    )
    assert len(reg) == 1
    assert reg[0]['id'] == 'portal-4'
    assert 'view-18' in reg[0]['evidence_ids']


def test_wave3_lidar_doorway_pass_through_accepts_numpy_arrays():
    """lidar_doorway_pass_through must never raise numpy truthiness ValueError."""
    from backend.agent.door_crossing import lidar_doorway_pass_through

    portal = {'x': 0.0, 'y': -1.5, 'yaw': -np.pi / 2.0, 'width_m': 1.60}
    pose = (0.0, 0.0, -np.pi / 2.0)
    origin = np.array([0.0, 0.0], dtype=float)
    ends = np.array(
        [[-0.3, -3.5], [-0.15, -3.5], [0.0, -3.5], [0.15, -3.5], [0.3, -3.5]],
        dtype=float,
    )
    hits = np.array([False, False, False, False, False], dtype=bool)
    res_clear = lidar_doorway_pass_through(
        portal, pose, {'origin': origin, 'ends': ends, 'hits': hits}, rays_in_map_frame=True
    )
    assert res_clear['status'] == 'clear_pass_through'
    assert res_clear['blocking_hits'] == 0

    blocked_ends = np.array(
        [[-0.2, -1.5], [0.0, -1.5], [0.2, -1.5]],
        dtype=float,
    )
    blocked_hits = np.array([True, True, True], dtype=bool)
    res_blocked = lidar_doorway_pass_through(
        portal, pose, {'origin': origin, 'ends': blocked_ends, 'hits': blocked_hits}, rays_in_map_frame=True
    )
    assert res_blocked['status'] == 'blocked_barrier'
    assert res_blocked['blocking_hits'] >= 2


def test_wave3_vlm_num_ctx_capped_at_2048_and_cv_worker_timeout(monkeypatch):
    """All local VLM Ollama calls use num_ctx=2048 by default to prevent host swap thrashing."""
    from nara_detection_preview import IsolatedCVWorker
    from nara_rgbd_mapping import DEFAULT_OPENING_EVIDENCE_TTL_S, DEFAULT_VLM_NUM_CTX, MappingService, _vlm_num_ctx

    assert DEFAULT_VLM_NUM_CTX == 2048
    assert DEFAULT_OPENING_EVIDENCE_TTL_S == 45.0
    monkeypatch.delenv('NARA_VLM_NUM_CTX', raising=False)
    monkeypatch.delenv('NARA_OLLAMA_NUM_CTX', raising=False)
    assert _vlm_num_ctx('qwen3.5:2b') == 2048
    monkeypatch.setenv('NARA_VLM_NUM_CTX', '1536')
    assert _vlm_num_ctx('qwen3.5:2b') == 1536
    monkeypatch.setenv('NARA_VLM_NUM_CTX', '16384')
    assert _vlm_num_ctx('qwen3.5:2b') == 4096
    monkeypatch.delenv('NARA_VLM_NUM_CTX', raising=False)

    # Verify _inspect_local_door_region sends num_ctx=2048
    service = MappingService.__new__(MappingService)
    reply = Mock()
    reply.raise_for_status = Mock()
    reply.json.return_value = {
        'message': {
            'content': json.dumps({
                'candidate': 'door', 'bbox': [100, 100, 900, 950], 'state': 'open',
                'kind': 'unknown', 'passage_class': 'open_passage',
                'floor_continues_unbroken': True, 'glass_cues_visible': False,
                'interior_clearly_visible': True, 'handle_bbox': None,
                'description': 'Passagem aberta.',
            })
        }
    }
    post = Mock(return_value=reply)
    monkeypatch.setattr('nara_rgbd_mapping.requests.post', post)
    monkeypatch.setattr('backend.agent.door_detail.inspect_local_door_region', None, raising=False)
    service._inspect_local_door_region('ZmFrZQ==', 'qwen3.5:2b')
    sent = post.call_args.kwargs['json']
    assert sent['options']['num_ctx'] == 2048

    worker = IsolatedCVWorker()
    assert worker._timeout_s >= 25.0
    assert worker._cold_timeout_s >= 45.0


def test_wave3_observe_queues_when_busy_and_sofa_stays_fresh_120s(monkeypatch):
    """Explicit observe() queues behind an in-flight VLM job; Room 104 sofa stays fresh 120 s."""
    from backend.agent.context import destination_landmarks
    from nara_rgbd_mapping import MappingService

    monkeypatch.setenv('NARA_AI_ENABLED', '1')
    service = MappingService.__new__(MappingService)
    service.lock = threading.RLock()
    service.suspended = False
    service.generation = 3
    service.map = object()
    service.memory = object()
    service.status = {}
    service.node = SimpleNamespace(reset_in_progress=False)
    busy_future = Mock()
    busy_future.done.return_value = False
    service.future = busy_future
    service.worker = Mock()
    service._prepare_capture = lambda: (('pkt',), {'x': 0.0, 'y': 0.0, 'yaw': 0.0, 'frame_id': 'map'})

    res = service.observe('qwen3.5:2b')
    assert res['accepted'] is True
    assert res['queued'] is True
    assert service._pending_user_observe is not None
    service.worker.submit.assert_not_called()

    # Once busy_future completes, _dispatch_perception_event drains _pending_user_observe first
    busy_future.done.return_value = True
    service._schedule_handle_observation = lambda: None
    service._schedule_frontal_door_inspection = lambda: False
    service._chat_recently_active = lambda now=None: False
    service._schedule_room_entry = lambda: None
    service.vlm_retry_after = 0.0
    service.events = SimpleNamespace(take=lambda **kw: None, has_pending=lambda *a: False)
    service.worker.submit.return_value = Mock()
    service._dispatch_perception_event()
    assert service._pending_user_observe is None
    service.worker.submit.assert_called_once()
    assert service.status['trigger'] == 'user_observe'

    # destination_landmarks keeps 75 s-old Room 104 sofa (rgbd_segmented_surface) while still expiring 75 s-old table_approach
    snap = {
        'frame_id': 'map', 'sensor_age_s': 0.1,
        'persistence': {'localization': 'slam_live'},
        'semantic_memory': {
            'active_region': 'region-2',
            'last_visit_stamp': 200.0,
            'last_visit_pose': [0.0, -3.0, 0.0],
            'visits': [{'id': 'visit-2', 'region_id': 'region-2'}],
            'keyframes': [
                {'id': 'view-43', 'visit_id': 'visit-2', 'region_id': 'region-2',
                 'analysis_status': 'detector_only', 'visit_time': 125.0, 'stamp_s': 125.0,
                 'object_ids': ['object-sofa', 'object-table']},
            ],
        },
        'objects': [
            {'id': 'object-sofa', 'label': 'sofá', 'semantic_status': 'detector_proposal',
             'affordance': 'landmark', 'geometry_status': 'rgbd_segmented_surface',
             'frame_id': 'map', 'region_id': 'region-2', 'place_association': 'nearby_observed_floor',
             'evidence_keyframe_id': 'view-43', 'instance_evidence': [{'stamp_s': 125.0}]},
            {'id': 'object-table', 'label': 'mesa', 'semantic_status': 'detector_proposal',
             'affordance': 'table_approach', 'geometry_status': 'rgbd_segmented_surface',
             'frame_id': 'map', 'region_id': 'region-2', 'place_association': 'nearby_observed_floor',
             'evidence_keyframe_id': 'view-43',
             'table_surface_evidence': [{'source': 'registered_rgbd_horizontal_plane', 'stamp_s': 125.0}]},
        ],
    }
    lms = destination_landmarks(snap)
    assert [o['id'] for o in lms] == ['object-sofa']


# ---------------------------------------------------------------------------
# Wave 4: Room 103 reopened portal dominance, Room 104 auto-frontal trigger
# not starved by Tier-2 queue, and sala_de_convivencia vs 1-vote sala_de_aula
# ---------------------------------------------------------------------------

def test_wave4_reopened_sliding_door_keeps_bound_portal_id_over_midslide_partials():
    """Exact Round 9 Room 103 case: established portal-4 (64 obs, 1.73 m) dominates transient portal-9 (5 obs, 1.34 m)."""
    from nara_detection_preview import bind_door_ids
    from nara_place_geometry import dominant_reopened_portal
    from nara_semantic_memory import SemanticMemory

    p4 = {
        'id': 'portal-4', 'frame_id': 'map', 'kind': 'visual_rgbd_door',
        'x': 23.92, 'y': 2.11, 'yaw': -1.53, 'width_m': 1.731,
        'tracking_status': 'confirmed', 'observation_stamps': [float(i) for i in range(64)],
        'evidence_ids': ['view-1'],
    }
    p9 = {
        'id': 'portal-9', 'frame_id': 'map', 'kind': 'visual_rgbd_door',
        'x': 23.34, 'y': 2.41, 'yaw': -1.26, 'width_m': 1.342,
        'tracking_status': 'confirmed', 'observation_stamps': [1.0, 2.0, 3.0, 4.0, 5.0],
        'evidence_ids': ['view-15'],
    }
    live_open = {
        'x': 23.85, 'y': 2.15, 'yaw': -1.50, 'width_m': 1.591,
        'source': 'opencv_rgbd_edges', 'kind': 'visual_rgbd_door', 'state': 'open',
    }

    assert dominant_reopened_portal(live_open, [p4, p9])['id'] == 'portal-4'
    # Synthetic 0-stamp ambiguous test portals MUST STILL return None!
    assert dominant_reopened_portal(
        live_open,
        [{**p4, 'observation_stamps': []}, {**p9, 'observation_stamps': []}],
    ) is None

    # bind_door_ids keeps portal-4 (never flips to jamb-*)
    door_obs = dict(live_open)
    bind_door_ids([door_obs], [], [], [p4, p9], 'map')
    assert door_obs['id'] == 'portal-4'

    # SemanticMemory.register_doors updates portal-4 cleanly
    mem = SemanticMemory()
    mem.portals = [dict(p4), dict(p9)]
    reg = mem.register_doors(
        [live_open],
        {'x': 23.9, 'y': 0.1, 'yaw': 1.57, 'frame_id': 'map', 'stamp_s': 260.0},
        'view-16',
    )
    assert len(reg) == 1
    assert reg[0]['id'] == 'portal-4'
    assert 'view-16' in reg[0]['evidence_ids']


def test_wave4_frontal_door_inspection_not_starved_by_tier2_queue(monkeypatch):
    """After approach_door arrival, a queued Tier-2 room_inspection must NOT block Tier-0 frontal door inspection."""
    from nara_perception_events import PerceptionEvents
    from nara_rgbd_mapping import MappingService

    monkeypatch.setenv('NARA_AI_ENABLED', '1')
    now = time.monotonic()
    service = MappingService.__new__(MappingService)
    service.lock = threading.RLock()
    service.suspended = False
    service.future = None
    service.vlm_retry_after = 0.0
    service.persistence_status = {'localization': 'slam_live'}
    service.handle_observation = None
    service.fixed_frame = 'map'
    service.generation = 1
    service.node = SimpleNamespace(chat_in_flight=False, last_chat_activity_at=now - 10.0)
    service.events = PerceptionEvents()
    # Enqueue a Tier-2 background room_inspection (deferred during approach_door)
    service.events.submit('room_inspection', 'room:1', 'region-1', ('dummy',))
    assert service.events.has_pending() is True
    assert service.events.has_pending_tier(0) is False

    # Calibrated frontal camera at (0, 0) looking along -Y toward portal-4 at (0, -1.72)
    tf = np.array([
        [-1.0,  0.0,  0.0,  0.0],
        [ 0.0,  0.0, -1.0,  0.0],
        [ 0.0, -1.0,  0.0,  1.2],
        [ 0.0,  0.0,  0.0,  1.0],
    ], dtype=float)
    rgb = np.zeros((480, 640, 3), dtype=np.uint8)
    depth = np.full((480, 640), 3.0, dtype=np.float32)
    k = np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]], dtype=float)
    service.packet = (rgb, depth, k, tf, 100.0, now)
    door = {
        'id': 'portal-4', 'frame_id': 'map', 'x': 0.0, 'y': -1.72, 'yaw': -np.pi / 2.0,
        'width_m': 1.61, 'opening_status': 'verifying', 'blocking_surface_measured': False,
    }
    service.detection_preview = {'received_at': now, 'capture_pose': [0.0, 0.0, -np.pi / 2.0], 'doors': [door], 'door_candidates': []}
    service.memory = SimpleNamespace(lock=threading.RLock(), latest_pose=[0.0, 0.0, -np.pi / 2.0], portals=[])
    service.closed_doors = SimpleNamespace(snapshot=lambda _p=None: [])
    service.slam_poses = {}
    service._direct_motion_active = lambda: False
    service._door_inspection_active_or_pending = lambda: False
    service._handle_session_guard_active = lambda: False
    service.get_opening_evidence = lambda _d, now=None: None
    captured = []
    service.request_door_inspection = lambda door_id, **kw: (captured.append((door_id, kw)) or {'accepted': True})

    # Even with Tier-2 queued (once chat grace has elapsed), frontal inspection fires!
    assert service._schedule_frontal_door_inspection() is True
    assert captured and captured[0][0] == 'portal-4'
    assert captured[0][1]['reason'] == 'auto_frontal_standoff'


def test_wave4_room104_lounge_beats_single_noisy_classroom_vote_and_glimpsed_ramp():
    """Exact Round 9 Room 104 labels + 1 noisy sala_de_aula vote resolve to sala_de_convivencia; real classrooms & ramp rooms stay intact."""
    from nara_semantic_memory import SemanticMemory, infer_room_from_labels

    r104_labels = ['cadeira', 'mesa', 'planta', 'estante', 'quadro', 'vaso', 'xícara', 'banco', 'rampa', 'corrimão']
    assert infer_room_from_labels(r104_labels, view_count=24) == 'sala_de_convivencia'
    # Room 105 ramp room without lounge furniture STILL classifies as sala_da_rampa!
    assert infer_room_from_labels(['rampa', 'corrimão'], view_count=3) == 'sala_da_rampa'
    # Real classroom with lousa/projetor STILL classifies as sala_de_aula!
    assert infer_room_from_labels(['lousa', 'carteira', 'mesa', 'cadeira'], view_count=4) == 'sala_de_aula'

    mem = SemanticMemory()
    # Add 1 noisy sala_de_aula view + 3 desconhecido views carrying Room 104 lounge furniture
    poses = [
        {'x': 0.0, 'y': -3.0, 'yaw': 0.0, 'frame_id': 'map', 'stamp_s': 1.0},
        {'x': 1.0, 'y': -3.0, 'yaw': 1.2, 'frame_id': 'map', 'stamp_s': 2.0},
        {'x': 2.0, 'y': -3.0, 'yaw': 2.4, 'frame_id': 'map', 'stamp_s': 3.0},
        {'x': 0.0, 'y': -4.5, 'yaw': -1.2, 'frame_id': 'map', 'stamp_s': 4.0},
    ]
    mem.add(poses[0], {'room_type': 'sala_de_aula', 'description': 'Mesa e cadeiras.', 'visible_labels': ['mesa', 'cadeira']}, [], 'img', 'vlm', 1.0, can_associate=lambda a, b: True, _persist=False)
    for idx, p in enumerate(poses[1:], 2):
        mem.add(p, {'room_type': 'desconhecido', 'description': 'Sala com móveis.', 'visible_labels': r104_labels}, [], 'img', 'vlm', float(idx), can_associate=lambda a, b: True, _persist=False)

    reg = mem.regions[0]
    assert reg['room_type'] == 'sala_de_convivencia'
    assert reg['name'] == 'Sala de convivência'

    # Even if LLM summarizer echoes the single noisy sala_de_aula vote, apply_summary overrides to sala_de_convivencia!
    req = {
        'id': reg['id'], 'revision': reg['revision'], 'room_type': reg['room_type'],
        'views': reg['independent_views'],
        'observations': [{'id': f['id'], 'analysis_revision': 0} for f in mem.keyframes],
    }
    applied = mem.apply_summary(
        req,
        {'room_type': 'sala_de_aula', 'name': 'Sala de aula', 'description': 'Mesas e cadeiras.',
         'evidence_ids': [mem.keyframes[0]['id'], mem.keyframes[1]['id']],
         'evidence_sufficient': True, 'exploration_action': 'allow_exit', 'exploration_reason': 'Ok.'},
        'nara-pilot-v2-q8',
    )
    assert applied is True
    assert reg['room_type'] == 'sala_de_convivencia'
    assert reg['name'] == 'Sala de convivência'


# ---------------------------------------------------------------------------
# Wave 5: Bound mechanism_open passes confirm_real_sensor_opening, closed-door
# inherits portal width_m for narrow refusal, and _inspect_local_door_region +
# _summarize never drift qwen3.5:2b / nara-pilot-v2 to num_ctx=8192/4096
# ---------------------------------------------------------------------------

def test_wave5_bound_mechanism_open_passes_real_sensor_confirmation_while_closed_fails(monkeypatch):
    """Bound portal-4 confirms open ONLY when mechanism_open AND real RGB-D+LiDAR+VLM agree; closed mechanism stays fail-closed."""
    from backend.agent.context import confirm_real_sensor_opening

    now_t = time.monotonic()
    pose = [23.92, 0.30, np.pi / 2.0]
    tf = np.array([
        [ 1.0,  0.0,  0.0, 23.92],
        [ 0.0,  0.0,  1.0,  0.30],
        [ 0.0, -1.0,  0.0,  1.20],
        [ 0.0,  0.0,  0.0,  1.00],
    ], dtype=float)
    rgb = np.zeros((480, 640, 3), dtype=np.uint8)
    depth = np.full((480, 640), 6.0, dtype=np.float32)
    k = np.array([[260.0, 0.0, 320.0], [0.0, 260.0, 240.0], [0.0, 0.0, 1.0]], dtype=float)
    pkt = (rgb, depth, k, tf, 200.0, now_t)
    portal = {
        'id': 'portal-4', 'frame_id': 'map', 'x': 23.92, 'y': 2.11, 'yaw': -np.pi / 2.0,
        'width_m': 1.59, 'tracking_status': 'confirmed',
    }
    open_ev = {
        'door_id': 'portal-4', 'source': 'frontal_rgbd_vlm', 'status': 'open_confirmed',
        'leaf_state': 'open', 'passage_class': 'open_passage', 'barrier_type': 'none_open_passage',
        'visual_state': 'open', 'candidate': 'door', 'blocking_surface_measured': False,
        'frame_id': 'map', 'map_id': 'map-w5', 'generation': 1,
        'received_at': now_t, 'recorded_monotonic': now_t, 'stamp_s': 200.0,
        'camera_range_m': 1.81, 'incidence_deg': 1.0,
    }
    state_box = {'state': 'mechanism_closed'}
    runtime = SimpleNamespace(
        portal_has_binding=lambda pid, *_a: pid == 'portal-4',
        portal_mechanism_evidence=lambda pid: {'portal_id': pid, 'state': state_box['state']} if pid == 'portal-4' else None,
    )
    node = SimpleNamespace(
        lock=threading.RLock(), scan_times={'front': now_t},
        safety_rays={'front': {
            'origin': [0.0, 0.0],
            'ends': [[5.0, float(lat)] for lat in np.linspace(-0.55, 0.55, 9)],
            'hits': [False] * 9,
        }},
        stop_requested=False, motion_epoch=1, last_decision=None, last_chat_activity_at=0.0, chat_in_flight=False,
        navigation=SimpleNamespace(active=False),
    )
    mapping = SimpleNamespace(
        lock=threading.RLock(), fixed_frame='map', suspended=False, generation=1,
        store=SimpleNamespace(manifest={'map_id': 'map-w5'}),
        packet=pkt, slam_poses={}, node=node,
        door_opening_evidence={'portal-4': open_ev},
        frontal_door_verdicts={'portal-4': open_ev},
        get_opening_evidence=lambda d, now=None: open_ev if (d.get('id') if isinstance(d, dict) else d) == 'portal-4' else None,
    )
    snap = {
        'frame_id': 'map', 'sensor_age_s': 0.1,
        'persistence': {'map_id': 'map-w5', 'localization': 'slam_live'},
        'semantic_memory': {'last_visit_pose': pose, 'portals': [portal]},
        'closed_doors': [],
        'door_opening_evidence': {'portal-4': open_ev},
    }
    monkeypatch.setattr('backend.doors.bound_device_runtime', lambda _n: runtime)

    # 1. Bound mechanism CLOSED -> strictly fail-closed ('bound_mechanism_required')!
    v_closed = confirm_real_sensor_opening(mapping, snap, portal, packet=pkt, node=node, now=now_t)
    assert v_closed['confirmed'] is False
    assert v_closed['reason'] == 'bound_mechanism_required'

    # 2. Bound mechanism OPEN + real RGB-D/LiDAR/VLM all open -> confirmed!
    state_box['state'] = 'mechanism_open'
    v_open = confirm_real_sensor_opening(mapping, snap, portal, packet=pkt, node=node, now=now_t)
    assert v_open['confirmed'] is True
    assert v_open['state'] == 'open_measured'


def test_wave5_closed_door_observation_inherits_narrow_portal_width_m():
    """Room 106 closed-door-* observation inherits portal-5 width_m=0.712 so narrow-door refusal fires."""
    from backend.agent.context import current_door_observations

    now_t = time.monotonic()
    pose = [24.0, 0.0, -np.pi / 2.0]
    p5 = {
        'id': 'portal-5', 'frame_id': 'map', 'x': 24.0, 'y': -1.58, 'yaw': np.pi / 2.0,
        'width_m': 0.712, 'tracking_status': 'confirmed',
    }
    closed_rec = {
        'id': 'closed-door-c9e50564a4dc', 'frame_id': 'map', 'state': 'closed_hypothesis',
        'kind': 'solid', 'source': 'rgbd_blocking_surface', 'position': [24.01, -1.60, 1.0],
        'capture_pose': {'x': 24.0, 'y': 0.0, 'yaw': -np.pi / 2.0},
        'age_s': 0.2, 'semantic_age_s': 0.2,
    }
    preview = {
        'received_at': now_t, 'capture_pose': pose,
        'doors': [],
        'door_candidates': [
            {'id': 'closed-door-c9e50564a4dc', 'frame_id': 'map', 'current_depth_verified': True, 'bbox': [0.35, 0.2, 0.65, 0.9]},
        ],
    }
    mapping = SimpleNamespace(
        lock=threading.RLock(), fixed_frame='map', suspended=False, generation=1,
        store=SimpleNamespace(manifest={'map_id': 'map-w5'}),
        packet=None, slam_poses={}, node=None,
        memory=SimpleNamespace(lock=threading.RLock(), latest_pose=tuple(pose), portals=[p5]),
        detection_preview=preview, detection_frames=deque([preview], maxlen=8),
        closed_doors=SimpleNamespace(snapshot=lambda _p=None: [closed_rec]),
    )
    snap = {
        'frame_id': 'map', 'sensor_age_s': 0.1,
        'persistence': {'map_id': 'map-w5', 'localization': 'slam_live'},
        'semantic_memory': {'last_visit_pose': pose, 'portals': [p5]},
        'closed_doors': [closed_rec],
    }
    obs = current_door_observations(mapping, snap)
    assert len(obs) == 1
    assert obs[0]['id'] == 'closed-door-c9e50564a4dc'
    assert obs[0]['width_m'] == pytest.approx(0.712, abs=1e-3)
    assert obs[0]['observed_portal_id'] == 'portal-5'


def test_wave5_live_vlm_door_region_and_v2_summarize_stay_at_num_ctx_2048(monkeypatch):
    """Unpatched _inspect_local_door_region and nara-pilot-v2 _summarize stay capped at num_ctx=2048."""
    from nara_rgbd_mapping import MappingService, _summarize_num_ctx

    monkeypatch.delenv('NARA_VLM_NUM_CTX', raising=False)
    monkeypatch.delenv('NARA_OLLAMA_NUM_CTX', raising=False)
    assert _summarize_num_ctx('nara-pilot-v2-q8') == 2048
    assert _summarize_num_ctx('qwen3.5:2b') == 2048
    assert _summarize_num_ctx('nara-pilot-q8') == 4096
    assert _summarize_num_ctx('qwen2.5:3b') == 8192

    # Live path MappingService._inspect_local_door_region -> door_detail.inspect_local_door_region
    # must preserve the unconstrained passage_class glass-safety prompt AND send num_ctx=2048!
    service = MappingService.__new__(MappingService)
    reply = Mock()
    reply.raise_for_status = Mock()
    reply.json.return_value = {
        'message': {
            'content': json.dumps({
                'candidate': 'door', 'bbox': [100, 100, 900, 950], 'state': 'open',
                'kind': 'unknown', 'passage_class': 'open_passage',
                'floor_continues_unbroken': True, 'glass_cues_visible': False,
                'interior_clearly_visible': True, 'handle_bbox': None,
                'description': 'Passagem aberta.',
            })
        }
    }
    post = Mock(return_value=reply)
    monkeypatch.setattr('backend.agent.door_detail.requests.post', post)
    service._inspect_local_door_region('ZmFrZQ==', 'qwen3.5:2b')
    sent = post.call_args.kwargs['json']
    assert sent['options']['num_ctx'] == 2048
    assert 'passage_class' in sent['messages'][0]['content']


# ---------------------------------------------------------------------------
# Wave 6: Room 103 outer-to-clear width tolerance (1.81 m -> 1.59 m) AND
# superseding stale pre-open closed_doors entries after fresh open_confirmed
# ---------------------------------------------------------------------------

def test_wave6_room103_outer_frame_181m_dominates_midslide_partial_and_supersedes_preopen_closed():
    """Exact Round 11 Phase C Room 103 geometry (portal-4 1.810 m vs portal-8 1.295 m, live 1.590 m) + pre-open closed_doors."""
    from backend.agent.context import _has_overlapping_closed_or_glass_cue
    from nara_closed_doors import ClosedDoorObservations
    from nara_detection_preview import bind_door_ids
    from nara_place_geometry import dominant_reopened_portal

    p4 = {
        'id': 'portal-4', 'frame_id': 'map', 'kind': 'visual_rgbd_door',
        'x': 23.90, 'y': 1.83, 'yaw': -1.55, 'width_m': 1.810,
        'tracking_status': 'confirmed', 'observation_stamps': [float(i) for i in range(64)],
    }
    p8 = {
        'id': 'portal-8', 'frame_id': 'map', 'kind': 'visual_rgbd_door',
        'x': 23.42, 'y': 2.18, 'yaw': -1.30, 'width_m': 1.295,
        'tracking_status': 'confirmed', 'observation_stamps': [1.0, 2.0],
    }
    live_open = {
        'x': 23.59, 'y': 2.10, 'yaw': -1.50, 'width_m': 1.590,
        'source': 'opencv_rgbd_edges', 'kind': 'visual_rgbd_door',
    }

    assert dominant_reopened_portal(live_open, [p4, p8])['id'] == 'portal-4'
    door_obs = dict(live_open)
    bind_door_ids([door_obs], [], [], [p4, p8], 'map')
    assert door_obs['id'] == 'portal-4'

    # Stale pre-open closed-door entry (observed_portal_id=None, stamp_s=100.0) at (23.90, 1.83)
    # gets tagged by set_opening_evidence() via geometric co-location when open_confirmed arrives at stamp_s=120.0!
    store = ClosedDoorObservations()
    store.entries.append({
        'id': 'closed-door-preopen', 'frame_id': 'map', 'state': 'closed_hypothesis',
        'position': [23.88, 1.85, 1.0], 'stamp_s': 100.0, 'observed_portal_id': None, 'age_s': 12.0,
    })
    open_ev = {
        'source': 'frontal_rgbd_vlm', 'status': 'open_confirmed', 'leaf_state': 'open',
        'blocking_surface_measured': False, 'frame_id': 'map', 'map_id': 'map-w6',
        'stamp_s': 120.0, 'x': 23.60, 'y': 2.08,
    }
    assert store.set_opening_evidence('jamb-ac66a26234d3', open_ev) is True
    assert store.entries[0]['opening_evidence']['status'] == 'open_confirmed'

    # 1. Pre-open closed record tagged by set_opening_evidence(stamp_s=120) -> NOT blocking!
    snap_opened = {
        'frame_id': 'map', 'persistence': {'map_id': 'map-w6'},
        'door_opening_evidence': {'portal-4': open_ev},
        'closed_doors': [dict(store.entries[0])],
    }
    has_closed, _ = _has_overlapping_closed_or_glass_cue(p4, snap_opened)
    assert has_closed is False

    # 2. If the door closes AGAIN after opening (stamp_s=130 > 120, untagged) -> MUST STAY FAIL-CLOSED!
    snap_reclosed = {
        **snap_opened,
        'closed_doors': [{
            'id': 'closed-door-reclosed', 'frame_id': 'map', 'state': 'closed_hypothesis',
            'position': [23.88, 1.85, 1.0], 'stamp_s': 130.0, 'age_s': 1.0,
        }],
    }
    has_reclosed, _ = _has_overlapping_closed_or_glass_cue(p4, snap_reclosed)
    assert has_reclosed is True


# ---------------------------------------------------------------------------
# Wave 7: project_measured_doors inner-upright corroboration (prevents 45 s
# doors=[] blackout on open Room 103) + 0.512 m portal-4 vs portal-10 merge
# ---------------------------------------------------------------------------

def test_wave7_project_measured_doors_inner_uprights_and_room103_0512m_merge():
    """Exact Round 12 Boot A Room 103: slanted outer outline in open air + real inner jambs stays visible, and portal-4 merges portal-10."""
    from nara_detection_preview import bind_door_ids, project_measured_doors
    from nara_place_geometry import compatible_portal_geometry, dominant_reopened_portal

    # 1. Exact R12 Session 053235 Room 103 portals: portal-4 (1.794 m, 64 obs) vs portal-10 (1.551 m, 4 obs, dist=0.512 m)
    p4 = {
        'id': 'portal-4', 'frame_id': 'map', 'kind': 'visual_rgbd_door',
        'x': 23.890, 'y': 1.776, 'yaw': -1.554, 'width_m': 1.794,
        'tracking_status': 'confirmed', 'observation_stamps': [float(i) for i in range(64)],
    }
    p10 = {
        'id': 'portal-10', 'frame_id': 'map', 'kind': 'visual_rgbd_door',
        'x': 23.575, 'y': 2.180, 'yaw': -1.331, 'width_m': 1.551,
        'tracking_status': 'confirmed', 'observation_stamps': [1.0, 2.0, 3.0, 4.0],
    }
    assert compatible_portal_geometry(p10, p4) is True
    live_r103 = {
        'x': 23.58, 'y': 2.15, 'yaw': -1.45, 'width_m': 1.610,
        'source': 'opencv_rgbd_edges', 'kind': 'visual_rgbd_door',
    }
    assert dominant_reopened_portal(live_r103, [p4, p10])['id'] == 'portal-4'
    obs_door = dict(live_r103)
    bind_door_ids([obs_door], [], [], [p4, p10], 'map')
    assert obs_door['id'] == 'portal-4'

    # 2. project_measured_doors corroborates inner_uprights (jambs) when slanted outer outline floats in empty air!
    #    Camera at (0, 0, 1.2) looking along +Y: doorposts at x=-0.80 and x=+0.80 (y=2.0), empty opening between them (depth=6.0).
    #    Outer frame_outline_3d right edge mistakenly sits at x=+0.45 (empty air!), while jambs sits at x=-0.80 and x=+0.80.
    tf = np.array([
        [ 1.0,  0.0,  0.0, 0.0],
        [ 0.0,  0.0,  1.0, 0.0],
        [ 0.0, -1.0,  0.0, 1.2],
        [ 0.0,  0.0,  0.0, 1.0],
    ], dtype=float)
    k = np.array([[260.0, 0.0, 320.0], [0.0, 260.0, 240.0], [0.0, 0.0, 1.0]], dtype=float)
    rgb = np.zeros((480, 640, 3), dtype=np.uint8)
    depth = np.full((480, 640), 6.0, dtype=np.float32)
    # Paint real physical wall/doorposts at depth=2.0 for x <= -0.76 (u <= 221) and x >= +0.76 (u >= 419)
    depth[:, :224] = 2.0
    depth[:, 416:] = 2.0
    now_t = 10.0
    packet = (rgb, depth, k, tf, 100.0, now_t)
    slanted_door = {
        'id': 'portal-4', 'frame_id': 'map', 'x': 0.0, 'y': 2.0, 'yaw': -np.pi / 2.0,
        'width_m': 1.60, 'width_basis': 'clear_aperture', 'source': 'opencv_rgbd_edges',
        'frame_outline_3d': [[-0.80, 2.0, 0.05], [-0.80, 2.0, 2.15], [0.45, 2.0, 2.15], [0.45, 2.0, 0.05]],
        'jambs': [[-0.80, 2.0, 1.2], [0.80, 2.0, 1.2]],
    }
    projected = project_measured_doors([{'received_at': now_t - 0.1, 'doors': [slanted_door]}], packet, now_t)
    assert len(projected) == 1
    assert projected[0]['id'] == 'portal-4'

    # 3. If BOTH physical doorposts disappear (empty depth=6.0 everywhere) -> MUST STILL drop to []!
    empty_pkt = (rgb, np.full((480, 640), 6.0, dtype=np.float32), k, tf, 101.0, now_t)
    assert project_measured_doors([{'received_at': now_t - 0.1, 'doors': [slanted_door]}], empty_pkt, now_t) == []











