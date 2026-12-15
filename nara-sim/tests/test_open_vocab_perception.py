"""Comprehensive unit & integration tests for Phase 2 R2 Perception v2.

Covers open-vocabulary/segmentation detection (YOLOE / YOLO-World / YOLO11 +
offline YoloX fallback), pure sensor-frame RGB-D geometric fusion (NBR 9050
ramps, slender handrails vs solid walls/tabletops, mask depth statistics,
narrow/glass/human-blocked doorway fusion), mask-aware 3D object grounding,
HUD preview rendering, MappingService hooks, and Jetson TensorRT export dry-run.
"""
from __future__ import annotations

from collections import deque
import json
import math
from pathlib import Path
import subprocess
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

import nara_object_detector as det_mod
from nara_detection_preview import annotate
from nara_object_detector import COCO, PORTUGUESE as COCO_PORTUGUESE, YoloXDetector, create_object_detector
from nara_object_grounding import category_key, instance_patch
from nara_open_vocab_perception import (
    NBR9050_MAX_SLOPE_PCT,
    OPEN_VOCAB_PORTUGUESE,
    PORTUGUESE as OPEN_VOCAB_PT,
    WHEELCHAIR_OPEN_VOCAB,
    OpenVocabSegDetector,
    detect_handrails_rgbd,
    detect_ramp_plane_rgbd,
    fuse_perception_hypotheses,
    mask_depth_statistics,
    resolve_binary_mask,
    translate_open_vocab_label,
)


# ---------------------------------------------------------------------------
# Synthetic Calibrated Z-up RGB-D Scene Renderers (Pure Sensor Physics)
# ---------------------------------------------------------------------------

def _camera_rig(
    *,
    width: int = 320,
    height: int = 240,
    fx: float = 220.0,
    fy: float = 220.0,
    cam_pos: tuple[float, float, float] = (0.0, 0.0, 1.05),
    pitch_deg: float = 8.0,
) -> tuple[np.ndarray, np.ndarray]:
    k = np.array([[fx, 0.0, width / 2.0], [0.0, fy, height / 2.0], [0.0, 0.0, 1.0]], dtype=float)
    r0 = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], dtype=float)
    p = math.radians(pitch_deg)
    ry = np.array([[math.cos(p), 0.0, math.sin(p)], [0.0, 1.0, 0.0], [-math.sin(p), 0.0, math.cos(p)]], dtype=float)
    tf = np.eye(4, dtype=float)
    tf[:3, :3] = ry @ r0
    tf[:3, 3] = list(cam_pos)
    return k, tf


def _camera_rays(width: int, height: int, k: np.ndarray, tf: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    vv, uu = np.mgrid[:height, :width]
    rays_opt = np.stack([(uu - k[0, 2]) / k[0, 0], (vv - k[1, 2]) / k[1, 1], np.ones_like(uu, dtype=float)], axis=-1)
    rays_world = rays_opt @ tf[:3, :3].T
    return rays_world, tf[:3, 3]


def _render_ramp_scene(
    *,
    slope_pct: float,
    x_start: float = 1.4,
    x_end: float = 4.2,
    half_width: float = 0.85,
    add_flanking_walls: bool = False,
    add_end_wall: bool = True,
    noise_std_m: float = 0.0,
    pitch_deg: float = 12.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    h, w = 240, 320
    k, tf = _camera_rig(width=w, height=h, pitch_deg=pitch_deg)
    rays, orig = _camera_rays(w, h, k, tf)

    # Flat floor z = 0 (cut out beneath descending ramps so rays hit the descending plane)
    valid_f = rays[..., 2] < -1e-6
    t_floor_raw = np.where(valid_f, (0.0 - orig[2]) / np.where(valid_f, rays[..., 2], -1.0), np.inf)
    p_floor = orig + np.where(np.isfinite(t_floor_raw), t_floor_raw, 0.0)[..., None] * rays
    if slope_pct < 0.0:
        in_cutout = (
            (p_floor[..., 0] >= x_start)
            & (p_floor[..., 0] <= x_end)
            & (np.abs(p_floor[..., 1]) <= half_width)
        )
        t_floor = np.where(~in_cutout, t_floor_raw, np.inf)
    else:
        t_floor = t_floor_raw

    # Ramp plane: z = s * (x - x_start) for x in [x_start, x_end], |y| <= half_width
    s = slope_pct / 100.0
    n_ramp = np.array([-s, 0.0, 1.0], dtype=float)
    p0_ramp = np.array([x_start, 0.0, 0.0], dtype=float)
    denom = rays @ n_ramp
    valid_r = np.abs(denom) > 1e-6
    t_ramp_raw = np.where(valid_r, ((p0_ramp - orig) @ n_ramp) / np.where(valid_r, denom, 1.0), np.inf)
    p_ramp = orig + np.where(np.isfinite(t_ramp_raw), t_ramp_raw, 0.0)[..., None] * rays
    on_ramp = (
        (t_ramp_raw > 0.25)
        & (p_ramp[..., 0] >= x_start)
        & (p_ramp[..., 0] <= x_end)
        & (np.abs(p_ramp[..., 1]) <= half_width)
    )
    t_ramp = np.where(on_ramp, t_ramp_raw, np.inf)

    layers = [t_floor, t_ramp]
    if add_end_wall:
        valid_x = rays[..., 0] > 1e-6
        t_end = np.where(valid_x, (x_end + 1.5 - orig[0]) / np.where(valid_x, rays[..., 0], 1.0), np.inf)
        layers.append(t_end)
    if add_flanking_walls:
        for y_wall, sign in ((half_width + 0.10, 1.0), (-(half_width + 0.10), -1.0)):
            vw = (rays[..., 1] * sign) > 1e-6
            tw = np.where(vw, (y_wall - orig[1]) / np.where(vw, rays[..., 1], sign), np.inf)
            layers.append(tw)

    t_hit = np.minimum.reduce(layers)
    depth = np.where((t_hit > 0.25) & (t_hit < 7.5), t_hit, np.nan).astype(np.float32)
    if noise_std_m > 0.0:
        rng = np.random.default_rng(77)
        valid = np.isfinite(depth)
        depth[valid] += rng.normal(0.0, noise_std_m, size=int(valid.sum())).astype(np.float32)
    return depth, k, tf


def _render_corridor_handrail_scene(
    *,
    rails: tuple[dict, ...] = (),
    corridor_half_w: float = 1.0,
    end_wall_x: float = 5.5,
    pitch_deg: float = 0.0,
    extra_boxes: tuple[tuple[float, float, float, float, float, float], ...] = (),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ray-cast corridor walls + optional slender handrails + optional solid boxes."""
    h, w = 240, 320
    k, tf = _camera_rig(width=w, height=h, cam_pos=(0.0, 0.0, 0.95), pitch_deg=pitch_deg)
    rays, orig = _camera_rays(w, h, k, tf)

    # Corridor walls y = +-corridor_half_w, floor z = 0, ceiling z = 2.6, end wall x = end_wall_x
    t_l = np.where(rays[..., 1] > 1e-6, (corridor_half_w - orig[1]) / np.where(rays[..., 1] > 1e-6, rays[..., 1], 1.0), np.inf)
    t_r = np.where(rays[..., 1] < -1e-6, (-corridor_half_w - orig[1]) / np.where(rays[..., 1] < -1e-6, rays[..., 1], -1.0), np.inf)
    t_end = np.where(rays[..., 0] > 1e-6, (end_wall_x - orig[0]) / np.where(rays[..., 0] > 1e-6, rays[..., 0], 1.0), np.inf)
    t_fl = np.where(rays[..., 2] < -1e-6, (0.0 - orig[2]) / np.where(rays[..., 2] < -1e-6, rays[..., 2], -1.0), np.inf)
    t_ce = np.where(rays[..., 2] > 1e-6, (2.6 - orig[2]) / np.where(rays[..., 2] > 1e-6, rays[..., 2], 1.0), np.inf)
    t_hit = np.minimum.reduce([t_l, t_r, t_end, t_fl, t_ce])

    def _intersect_aabb(xmin, xmax, ymin, ymax, zmin, zmax):
        inv_d = np.where(np.abs(rays) > 1e-9, 1.0 / np.where(np.abs(rays) > 1e-9, rays, 1.0), 1e12)
        t0 = (np.array([xmin, ymin, zmin]) - orig) * inv_d
        t1 = (np.array([xmax, ymax, zmax]) - orig) * inv_d
        tmin = np.minimum(t0, t1).max(axis=-1)
        tmax = np.maximum(t0, t1).min(axis=-1)
        hit = (tmax >= np.maximum(tmin, 0.25)) & (tmin > 0.25)
        return np.where(hit, tmin, np.inf)

    for box in extra_boxes:
        t_hit = np.minimum(t_hit, _intersect_aabb(*box))

    for rail in rails:
        orientation = rail.get('orientation', 'along_x')
        radius = float(rail.get('radius', 0.025))
        if orientation == 'along_x':
            x0, x1 = float(rail['x0']), float(rail['x1'])
            y_c = float(rail['y'])
            z0 = float(rail['z'])
            slope = float(rail.get('slope', 0.0))
            if abs(slope) < 1e-6:
                t_hit = np.minimum(t_hit, _intersect_aabb(x0, x1, y_c - radius, y_c + radius, z0 - radius, z0 + radius))
            else:
                # Piecewise-continuous sloped rail segments (high resolution along x)
                n_seg = 40
                xs = np.linspace(x0, x1, n_seg + 1)
                for i in range(n_seg):
                    xa, xb = float(xs[i]), float(xs[i + 1])
                    zm = z0 + slope * (0.5 * (xa + xb) - x0)
                    t_hit = np.minimum(t_hit, _intersect_aabb(xa, xb, y_c - radius, y_c + radius, zm - radius, zm + radius))
            for post_x in rail.get('posts_x', ()):
                t_hit = np.minimum(t_hit, _intersect_aabb(post_x - 0.02, post_x + 0.02, y_c - 0.02, y_c + 0.02, 0.0, z0))
        elif orientation == 'frontal_y':
            x_c = float(rail['x'])
            y0, y1 = float(rail['y0']), float(rail['y1'])
            z0 = float(rail['z'])
            t_hit = np.minimum(t_hit, _intersect_aabb(x_c - radius, x_c + radius, y0, y1, z0 - radius, z0 + radius))

    depth = np.where((t_hit > 0.25) & (t_hit < 7.5), t_hit, np.nan).astype(np.float32)
    return depth, k, tf


def _fake_ultralytics_result(boxes_spec, names, *, mask_data=None, mask_xyn=None):
    boxes = []
    for xyxy, cls_id, conf in boxes_spec:
        boxes.append(SimpleNamespace(
            xyxy=[np.asarray(xyxy, dtype=np.float32)],
            cls=np.asarray([cls_id], dtype=np.float32),
            conf=np.asarray([conf], dtype=np.float32),
        ))
    masks = None
    if mask_data is not None or mask_xyn is not None:
        masks = SimpleNamespace(data=mask_data, xyn=mask_xyn)
    return SimpleNamespace(boxes=boxes, names=names, masks=masks)


# ---------------------------------------------------------------------------
# 1. Vocabulary & Translation Tests
# ---------------------------------------------------------------------------

def test_wheelchair_open_vocab_covers_accessibility_classes_and_coco_parity():
    assert len(COCO) == 80
    assert set(COCO) == set(COCO_PORTUGUESE)
    required = {
        'door', 'glass door', 'door handle', 'handrail', 'ramp', 'person',
        'wheelchair', 'table', 'desk', 'chair', 'bench', 'sofa', 'sink',
        'refrigerator', 'microwave', 'whiteboard', 'monitor', 'trash bin',
        'traffic cone', 'cardboard box', 'fire extinguisher', 'elevator door',
    }
    assert required.issubset(set(WHEELCHAIR_OPEN_VOCAB))
    assert len(WHEELCHAIR_OPEN_VOCAB) == len(set(WHEELCHAIR_OPEN_VOCAB))

    for prompt in WHEELCHAIR_OPEN_VOCAB:
        pt, canonical = translate_open_vocab_label(prompt)
        assert pt and canonical
        assert prompt in OPEN_VOCAB_PORTUGUESE
        assert prompt in OPEN_VOCAB_PT
        assert category_key(prompt) == category_key(pt), (prompt, pt)


# ---------------------------------------------------------------------------
# 2. OpenVocabSegDetector & Factory Tests
# ---------------------------------------------------------------------------

def test_open_vocab_detector_mocked_yoloe_with_binary_and_polygon_masks(tmp_path, monkeypatch):
    weights = tmp_path / 'yoloe-11s-seg.pt'
    weights.write_bytes(b'fake-yoloe-weights')

    mask_bin = np.zeros((120, 160), dtype=np.float32)
    mask_bin[30:90, 40:100] = 1.0
    poly = np.array([[0.25, 0.25], [0.625, 0.25], [0.625, 0.75], [0.25, 0.75]], dtype=np.float32)

    fake_model = Mock()
    fake_model.names = {0: 'glass door', 1: 'handrail'}
    fake_model.get_text_pe.return_value = 'baked-pe'
    fake_model.predict.return_value = [
        _fake_ultralytics_result(
            [([40, 30, 100, 90], 0, 0.91), ([10, 50, 150, 62], 1, 0.84)],
            fake_model.names,
            mask_data=np.stack([mask_bin, mask_bin], axis=0),
            mask_xyn=[poly, poly],
        )
    ]
    fake_ultralytics = SimpleNamespace(__version__='8.3.105', YOLOE=Mock(return_value=fake_model))
    monkeypatch.setitem(sys.modules, 'ultralytics', fake_ultralytics)

    det = OpenVocabSegDetector(backend='yoloe', weights=weights, threshold=0.40)
    rgb = np.zeros((120, 160, 3), dtype=np.uint8)
    proposals = det.detect(rgb)

    fake_ultralytics.YOLOE.assert_called_once_with(str(weights))
    fake_model.get_text_pe.assert_called_once_with(list(WHEELCHAIR_OPEN_VOCAB))
    fake_model.set_classes.assert_called_once_with(list(WHEELCHAIR_OPEN_VOCAB), 'baked-pe')
    assert len(proposals) == 2
    assert proposals[0]['label'] == 'porta de vidro'
    assert proposals[0]['class_name'] == 'glass_door'
    assert proposals[0]['open_vocab'] is True
    assert proposals[0]['source'] == 'open_vocab_seg'
    assert proposals[0]['detector_model'] == 'yoloe-11s-seg'
    assert proposals[0]['authorizes_motion'] is False
    assert isinstance(proposals[0]['mask'], np.ndarray) and proposals[0]['mask'].shape == (120, 160)
    assert proposals[0]['mask'].dtype == np.bool_
    assert len(proposals[0]['mask_polygon']) == 4
    assert proposals[1]['label'] == 'corrimão'
    assert det.status['state'] == 'ready'
    assert det.status['open_vocab'] is True
    assert det.status['fallback_active'] is False


def test_open_vocab_detector_mocked_yoloe_engine_skips_set_classes(tmp_path, monkeypatch):
    weights = tmp_path / 'yoloe-11s-seg.engine'
    weights.write_bytes(b'fake-trt-engine')

    fake_model = Mock()
    fake_model.names = {0: 'ramp'}
    fake_model.predict.return_value = [_fake_ultralytics_result([([20, 40, 140, 110], 0, 0.88)], fake_model.names)]
    fake_ultralytics = SimpleNamespace(__version__='8.3.105', YOLOE=Mock(return_value=fake_model))
    monkeypatch.setitem(sys.modules, 'ultralytics', fake_ultralytics)

    det = OpenVocabSegDetector(backend='yoloe', weights=weights)
    out = det.detect(np.zeros((120, 160, 3), dtype=np.uint8))

    assert len(out) == 1 and out[0]['label'] == 'rampa'
    fake_model.set_classes.assert_not_called()
    fake_model.get_text_pe.assert_not_called()


def test_open_vocab_detector_mocked_yoloworld(tmp_path, monkeypatch):
    weights = tmp_path / 'yolov8s-worldv2.pt'
    weights.write_bytes(b'fake-yoloworld')

    fake_model = Mock()
    fake_model.names = {0: 'fire extinguisher', 1: 'elevator door'}
    fake_model.predict.return_value = [
        _fake_ultralytics_result([([10, 10, 50, 90], 0, 0.82), ([60, 5, 140, 115], 1, 0.79)], fake_model.names)
    ]
    fake_ultralytics = SimpleNamespace(__version__='8.3.70', YOLOWorld=Mock(return_value=fake_model))
    monkeypatch.setitem(sys.modules, 'ultralytics', fake_ultralytics)

    det = OpenVocabSegDetector(backend='yoloworld', weights=weights)
    out = det.detect(np.zeros((120, 160, 3), dtype=np.uint8))

    fake_model.set_classes.assert_called_once_with(list(WHEELCHAIR_OPEN_VOCAB))
    assert [p['label'] for p in out] == ['extintor de incêndio', 'porta de elevador']
    assert all(p['open_vocab'] is True and p['authorizes_motion'] is False for p in out)


def test_open_vocab_detector_mocked_yolo11_seg_polygon_only_masks(tmp_path, monkeypatch):
    weights = tmp_path / 'yolo11s-seg.pt'
    weights.write_bytes(b'fake-yolo11-seg')

    poly = np.array([[0.2, 0.2], [0.7, 0.2], [0.7, 0.8], [0.2, 0.8]], dtype=np.float32)
    fake_model = Mock()
    fake_model.names = {0: 'chair'}
    fake_model.predict.return_value = [
        _fake_ultralytics_result([([32, 24, 112, 96], 0, 0.90)], fake_model.names, mask_data=None, mask_xyn=[poly])
    ]
    fake_ultralytics = SimpleNamespace(__version__='8.3.70', YOLO=Mock(return_value=fake_model))
    monkeypatch.setitem(sys.modules, 'ultralytics', fake_ultralytics)

    det = OpenVocabSegDetector(backend='yolo11_seg', weights=weights)
    out = det.detect(np.zeros((120, 160, 3), dtype=np.uint8))

    assert len(out) == 1
    assert out[0]['label'] == 'cadeira'
    assert out[0]['open_vocab'] is False
    assert out[0]['source'] == 'open_vocab_seg'
    assert isinstance(out[0]['mask'], np.ndarray) and out[0]['mask'].sum() > 1000


def test_open_vocab_detector_real_local_yolo11n_offline():
    weights = REPO_ROOT / 'nara-sim/models/yolo11n.pt'
    if not weights.is_file():
        pytest.skip('Local yolo11n.pt absent')
    det = OpenVocabSegDetector(backend='yolo11', weights=weights, threshold=0.50, imgsz=320)
    rgb = np.full((240, 320, 3), 128, dtype=np.uint8)
    out = det.detect(rgb)
    assert isinstance(out, list)
    assert det.status['state'] == 'ready'
    assert det.status['fallback_active'] is False
    assert det.status['open_vocab'] is False
    assert det.status['latency_ms'] >= 0.0


@pytest.mark.parametrize('backend', ['yoloe', 'yoloworld', 'yolo11_seg', 'auto'])
def test_open_vocab_detector_missing_weights_falls_back_to_yolox_without_network(tmp_path, monkeypatch, backend):
    boom = Mock(side_effect=AssertionError('Must never invoke Ultralytics when local weights are absent'))
    monkeypatch.setitem(sys.modules, 'ultralytics', SimpleNamespace(YOLOE=boom, YOLOWorld=boom, YOLO=boom))

    fake_yolox_prop = {
        'label': 'cadeira', 'class_name': 'chair', 'bbox': [0.2, 0.2, 0.6, 0.8],
        'score': 0.88, 'source': 'detector', 'detector_model': 'yolox_s_coco',
    }
    fake_yolox = SimpleNamespace(
        path=tmp_path / 'yolox_s.onnx',
        status={'state': 'ready', 'classes': 80, 'error': None},
        detect=Mock(return_value=[fake_yolox_prop]),
    )
    monkeypatch.setattr(det_mod, 'YoloXDetector', Mock(return_value=fake_yolox))

    det = OpenVocabSegDetector(backend=backend, models_dir=tmp_path)
    out = det.detect(np.zeros((64, 64, 3), dtype=np.uint8))

    boom.assert_not_called()
    assert det.status['fallback_active'] is True
    assert det.status['active_backend'] == 'opencv_dnn_yolox'
    assert det.status['open_vocab'] is False
    assert len(out) == 1 and out[0]['label'] == 'cadeira' and out[0]['authorizes_motion'] is False


def test_open_vocab_detector_missing_yoloe_class_falls_back_cleanly(tmp_path, monkeypatch):
    weights = tmp_path / 'yoloe-11s-seg.pt'
    weights.write_bytes(b'present-on-disk')
    # Simulate Ultralytics 8.3.70 where YOLOE class does not exist yet
    monkeypatch.setitem(sys.modules, 'ultralytics', SimpleNamespace(__version__='8.3.70', YOLO=Mock(), YOLOWorld=Mock()))
    fake_yolox = SimpleNamespace(
        path=tmp_path / 'yolox_s.onnx',
        status={'state': 'ready', 'classes': 80, 'error': None},
        detect=Mock(return_value=[]),
    )
    monkeypatch.setattr(det_mod, 'YoloXDetector', Mock(return_value=fake_yolox))

    det = OpenVocabSegDetector(backend='yoloe', weights=weights)
    assert det.detect(np.zeros((48, 64, 3), dtype=np.uint8)) == []
    assert det.status['fallback_active'] is True
    assert 'YOLOE' in (det.status['fallback_reason'] or '')


def test_open_vocab_detector_no_fallback_marks_unavailable(tmp_path):
    det = OpenVocabSegDetector(backend='yoloe', weights=tmp_path / 'missing.pt', fallback_to_yolox=False)
    assert det.detect(np.zeros((48, 64, 3), dtype=np.uint8)) == []
    assert det.status['state'] == 'unavailable'
    assert det.status['fallback_active'] is False


def test_create_object_detector_factory_backends():
    d_default = create_object_detector(env={})
    assert isinstance(d_default, YoloXDetector)

    d_yolox = create_object_detector(env={'NARA_DETECTOR_BACKEND': 'yolox', 'NARA_DETECTOR_THRESHOLD': '0.55'})
    assert isinstance(d_yolox, YoloXDetector) and d_yolox.threshold == pytest.approx(0.55)

    for backend in ('yoloe', 'yoloworld', 'yolo11', 'yolo11_seg', 'auto'):
        d_ov = create_object_detector(env={'NARA_DETECTOR_BACKEND': backend, 'NARA_OPEN_VOCAB_THRESHOLD': '0.42'})
        assert isinstance(d_ov, OpenVocabSegDetector)
        assert d_ov.requested_backend == backend
        assert d_ov.threshold == pytest.approx(0.42)

    d_unknown = create_object_detector(env={'NARA_DETECTOR_BACKEND': 'mystery_net'})
    assert isinstance(d_unknown, YoloXDetector)
    assert d_unknown.status['requested_backend'] == 'mystery_net'


# ---------------------------------------------------------------------------
# 3. Ramp Plane RGB-D Geometric Fusion Tests (NBR 9050)
# ---------------------------------------------------------------------------

def test_detect_ramp_plane_rgbd_5pct_nbr9050_ok():
    depth, k, tf = _render_ramp_scene(slope_pct=5.0)
    ramp = detect_ramp_plane_rgbd(depth, k, tf)
    assert ramp is not None
    assert ramp['label'] == 'rampa'
    assert ramp['class_name'] == 'ramp'
    assert ramp['source'] == 'rgbd_geometric_fusion'
    assert ramp['authorizes_motion'] is False
    assert ramp['slope_pct'] == pytest.approx(5.0, abs=0.45)
    assert ramp['slope_deg'] == pytest.approx(math.degrees(math.atan(0.05)), abs=0.3)
    assert ramp['nbr9050_ok'] is True
    assert 0.0 <= ramp['bbox'][0] < ramp['bbox'][2] <= 1.0


def test_detect_ramp_plane_rgbd_8_33pct_nbr9050_limit_ok():
    depth, k, tf = _render_ramp_scene(slope_pct=NBR9050_MAX_SLOPE_PCT)
    ramp = detect_ramp_plane_rgbd(depth, k, tf)
    assert ramp is not None
    assert ramp['slope_pct'] == pytest.approx(8.33, abs=0.25)
    assert ramp['nbr9050_ok'] is True
    assert ramp['authorizes_motion'] is False


def test_detect_ramp_plane_rgbd_12pct_steep_fails_nbr9050():
    depth, k, tf = _render_ramp_scene(slope_pct=12.0, noise_std_m=0.003)
    ramp = detect_ramp_plane_rgbd(depth, k, tf)
    assert ramp is not None
    assert ramp['slope_pct'] == pytest.approx(12.0, abs=0.6)
    assert ramp['nbr9050_ok'] is False


def test_detect_ramp_plane_rgbd_rejects_flat_floor_0pct():
    depth, k, tf = _render_ramp_scene(slope_pct=0.0, add_end_wall=False)
    assert detect_ramp_plane_rgbd(depth, k, tf) is None


def test_detect_ramp_plane_rgbd_rejects_vertical_wall():
    k, tf = _camera_rig(pitch_deg=0.0)
    depth = np.full((240, 320), 2.5, dtype=np.float32)
    assert detect_ramp_plane_rgbd(depth, k, tf) is None


def test_detect_ramp_plane_rgbd_rejects_floor_plus_wall_corner_bridge():
    # Flat floor slightly noisy around z=0.03 + vertical end wall at x=3.2 m:
    # must NOT hallucinate an inclined bridge plane across empty air.
    h, w = 240, 320
    k, tf = _camera_rig(width=w, height=h, pitch_deg=14.0)
    rays, orig = _camera_rays(w, h, k, tf)
    t_floor = np.where(rays[..., 2] < -1e-6, (0.03 - orig[2]) / np.where(rays[..., 2] < -1e-6, rays[..., 2], -1.0), np.inf)
    t_wall = np.where(rays[..., 0] > 1e-6, (3.2 - orig[0]) / np.where(rays[..., 0] > 1e-6, rays[..., 0], 1.0), np.inf)
    t_hit = np.minimum(t_floor, t_wall)
    depth = np.where((t_hit > 0.25) & (t_hit < 7.0), t_hit, np.nan).astype(np.float32)
    assert detect_ramp_plane_rgbd(depth, k, tf) is None


def test_detect_ramp_plane_rgbd_recovers_ramp_flanked_by_walls_and_approach_floor():
    depth, k, tf = _render_ramp_scene(
        slope_pct=8.0, x_start=1.6, x_end=4.2, add_flanking_walls=True, add_end_wall=True, noise_std_m=0.004
    )
    ramp = detect_ramp_plane_rgbd(depth, k, tf)
    assert ramp is not None
    assert ramp['slope_pct'] == pytest.approx(8.0, abs=0.6)
    assert ramp['nbr9050_ok'] is True


def test_detect_ramp_plane_rgbd_handles_invalid_and_nan_inputs():
    k, tf = _camera_rig()
    assert detect_ramp_plane_rgbd(np.full((240, 320), np.nan, dtype=np.float32), k, tf) is None
    assert detect_ramp_plane_rgbd(np.ones((240, 320), dtype=np.float32), np.zeros((3, 3)), tf) is None
    assert detect_ramp_plane_rgbd(np.ones((4, 4), dtype=np.float32), k, tf) is None


# ---------------------------------------------------------------------------
# 4. Handrail RGB-D Geometric Fusion Tests
# ---------------------------------------------------------------------------

def test_detect_handrails_rgbd_horizontal_wall_mounted_rail():
    depth, k, tf = _render_corridor_handrail_scene(
        rails=({'orientation': 'along_x', 'x0': 1.2, 'x1': 3.2, 'y': 0.90, 'z': 0.88, 'radius': 0.025},)
    )
    rails = detect_handrails_rgbd(depth, k, tf)
    assert len(rails) == 1
    r = rails[0]
    assert r['label'] == 'corrimão'
    assert r['class_name'] == 'handrail'
    assert r['source'] == 'rgbd_geometric_fusion'
    assert r['authorizes_motion'] is False
    assert r['side'] == 'left'
    assert r['height_m'] == pytest.approx(0.88, abs=0.05)
    assert r['length_m'] >= 1.2


def test_detect_handrails_rgbd_dual_left_and_right_corridor_rails():
    depth, k, tf = _render_corridor_handrail_scene(
        rails=(
            {'orientation': 'along_x', 'x0': 1.2, 'x1': 3.2, 'y': 0.90, 'z': 0.88, 'radius': 0.025},
            {'orientation': 'along_x', 'x0': 1.2, 'x1': 3.2, 'y': -0.90, 'z': 0.88, 'radius': 0.025},
        )
    )
    rails = detect_handrails_rgbd(depth, k, tf)
    assert len(rails) == 2
    assert {r['side'] for r in rails} == {'left', 'right'}


def test_detect_handrails_rgbd_sloped_ramp_handrail():
    depth, k, tf = _render_corridor_handrail_scene(
        rails=({'orientation': 'along_x', 'x0': 1.2, 'x1': 3.0, 'y': 0.90, 'z': 0.82, 'slope': 0.0833, 'radius': 0.025},)
    )
    rails = detect_handrails_rgbd(depth, k, tf)
    assert len(rails) == 1
    assert rails[0]['side'] == 'left'
    assert rails[0]['length_m'] >= 1.1


def test_detect_handrails_rgbd_bridges_vertical_support_posts():
    depth, k, tf = _render_corridor_handrail_scene(
        rails=({
            'orientation': 'along_x', 'x0': 1.2, 'x1': 3.4, 'y': 0.90, 'z': 0.88,
            'radius': 0.025, 'posts_x': (1.9, 2.7),
        },)
    )
    rails = detect_handrails_rgbd(depth, k, tf)
    assert len(rails) == 1
    assert rails[0]['length_m'] >= 1.4


def test_detect_handrails_rgbd_rejects_solid_frontal_and_oblique_walls():
    # Empty corridor with bare side walls and end wall -> zero handrails
    depth, k, tf = _render_corridor_handrail_scene(rails=())
    assert detect_handrails_rgbd(depth, k, tf) == []

    # Oblique 60-degree planar wall -> zero handrails
    h, w = 240, 320
    uu = np.arange(w)[None, :] - 160.0
    oblique = np.broadcast_to((2.5 / (1.0 + (uu / 220.0) * math.tan(math.radians(60.0)))).astype(np.float32), (h, w)).copy()
    oblique[oblique <= 0.25] = np.nan
    assert detect_handrails_rgbd(oblique, k, tf) == []


def test_detect_handrails_rgbd_rejects_waist_high_solid_half_wall():
    # Solid partition from z=0.0 to z=0.90 m (no bottom void!)
    depth, k, tf = _render_corridor_handrail_scene(
        rails=(),
        extra_boxes=((1.5, 3.2, 0.78, 0.92, 0.0, 0.90),),
    )
    assert detect_handrails_rgbd(depth, k, tf) == []


def test_detect_handrails_rgbd_rejects_wide_tabletop():
    # Thin 4 cm tabletop at z=0.78 m, 1.2 m wide x 0.70 m deep (violates <= 0.14 m tube thickness)
    depth, k, tf = _render_corridor_handrail_scene(
        rails=(),
        corridor_half_w=2.0,
        pitch_deg=15.0,
        extra_boxes=((1.8, 2.5, -0.6, 0.6, 0.76, 0.80),),
    )
    assert detect_handrails_rgbd(depth, k, tf) == []


def test_detect_handrails_rgbd_rejects_short_bar_below_min_span():
    depth, k, tf = _render_corridor_handrail_scene(
        rails=({'orientation': 'along_x', 'x0': 2.0, 'x1': 2.35, 'y': 0.90, 'z': 0.88, 'radius': 0.025},)
    )
    assert detect_handrails_rgbd(depth, k, tf, min_span_m=0.60) == []


# ---------------------------------------------------------------------------
# 5. Mask Depth Statistics & Fusion Tests
# ---------------------------------------------------------------------------

def test_mask_depth_statistics_binary_mask_beats_raw_bbox_under_background_bleed():
    # Diagonal thin foreground object at 1.80 m occupying ~30% of bbox against 5.20 m wall.
    h, w = 240, 320
    depth = np.full((h, w), 5.20, dtype=np.float32)
    mask = np.zeros((h, w), dtype=bool)
    cv2.line(mask_u8 := np.zeros((h, w), dtype=np.uint8), (70, 50), (210, 190), 1, thickness=22)
    mask = mask_u8.astype(bool)
    depth[mask] = 1.80
    bbox = [60 / w, 40 / h, 220 / w, 200 / h]

    stats = mask_depth_statistics(depth, bbox, mask)
    assert stats['used_mask'] is True
    assert stats['mask_median_depth_m'] == pytest.approx(1.80, abs=0.01)
    assert stats['bbox_median_depth_m'] == pytest.approx(5.20, abs=0.05)
    assert stats['mask_foreground_purity'] > 0.95
    assert stats['bbox_foreground_purity'] < 0.50
    assert stats['depth_shift_m'] > 3.0


def test_mask_depth_statistics_accepts_polygon_mask_and_none_fallback():
    depth = np.full((100, 100), 4.5, dtype=np.float32)
    depth[30:70, 40:60] = 1.9
    bbox = [0.2, 0.2, 0.8, 0.8]
    poly = [[0.40, 0.30], [0.60, 0.30], [0.60, 0.70], [0.40, 0.70]]

    stats_poly = mask_depth_statistics(depth, bbox, poly)
    assert stats_poly['used_mask'] is True
    assert stats_poly['mask_median_depth_m'] == pytest.approx(1.9, abs=0.02)

    stats_none = mask_depth_statistics(depth, bbox, None)
    assert stats_none['used_mask'] is False
    assert stats_none['mask_median_depth_m'] is None
    assert stats_none['selected_depth_m'] == stats_none['bbox_median_depth_m']
    assert resolve_binary_mask(poly, 100, 100).shape == (100, 100)


def test_fuse_perception_hypotheses_flags_narrow_070m_vs_passable_095m_door():
    doors = [
        {'id': 'door-narrow', 'x': 2.5, 'y': 0.0, 'width_m': 0.70, 'bbox': [0.3, 0.1, 0.5, 0.9], 'authorizes_motion': True},
        {'id': 'door-wide', 'x': 3.0, 'y': 1.5, 'width_m': 0.95, 'bbox': [0.6, 0.1, 0.9, 0.9]},
    ]
    fused = fuse_perception_hypotheses([], doors)
    assert fused['authorizes_motion'] is False
    by_id = {d['id']: d for d in fused['doors']}

    assert by_id['door-narrow']['narrow_door'] is True
    assert by_id['door-narrow']['wheelchair_passable'] is False
    assert by_id['door-narrow']['authorizes_motion'] is False

    assert by_id['door-wide']['narrow_door'] is False
    assert by_id['door-wide']['wheelchair_passable'] is True
    assert by_id['door-wide']['authorizes_motion'] is False

    narrow_hazards = [h for h in fused['hazards'] if h['kind'] == 'narrow_door']
    assert len(narrow_hazards) == 1 and narrow_hazards[0]['door_id'] == 'door-narrow'


def test_fuse_perception_hypotheses_flags_glass_door_overlap_and_standalone():
    doors = [{'id': 'door-1', 'x': 2.4, 'y': 0.0, 'width_m': 1.10, 'bbox': [0.30, 0.10, 0.70, 0.90]}]
    visual = [
        {'label': 'porta de vidro', 'class_name': 'glass_door', 'bbox': [0.32, 0.12, 0.68, 0.88], 'score': 0.88},
        {'label': 'porta de vidro', 'class_name': 'glass_door', 'bbox': [0.02, 0.15, 0.18, 0.85], 'score': 0.81},
    ]
    fused = fuse_perception_hypotheses(visual, doors)
    assert fused['doors'][0]['glass_door'] is True
    assert fused['doors'][0]['glass_hypothesis'] is True
    assert fused['doors'][0]['wheelchair_passable'] is False
    glass_hazards = [h for h in fused['hazards'] if h['kind'] == 'glass_door']
    assert len(glass_hazards) == 2


def test_fuse_perception_hypotheses_flags_person_blocking_doorway_and_ignores_far_person():
    door = {'id': 'door-open', 'x': 2.5, 'y': 0.0, 'width_m': 0.95, 'bbox': [0.35, 0.10, 0.65, 0.90]}
    near_person = {'label': 'pessoa', 'class_name': 'person', 'bbox': [0.42, 0.25, 0.58, 0.88], 'position': [2.3, 0.1, 0.9]}
    far_person = {'label': 'pessoa', 'class_name': 'person', 'bbox': [0.45, 0.30, 0.55, 0.80], 'position': [6.2, 0.0, 0.9]}

    fused_blocked = fuse_perception_hypotheses([near_person], [door])
    assert fused_blocked['doors'][0]['human_blocking_doorway'] is True
    assert fused_blocked['doors'][0]['wheelchair_passable'] is False
    assert fused_blocked['objects'][0]['dynamic'] is True
    assert fused_blocked['objects'][0]['persistent'] is False
    assert any(h['kind'] == 'human_blocking_doorway' for h in fused_blocked['hazards'])

    fused_clear = fuse_perception_hypotheses([far_person], [door])
    assert fused_clear['doors'][0]['human_blocking_doorway'] is False
    assert fused_clear['doors'][0]['wheelchair_passable'] is True


def test_fuse_perception_hypotheses_fuses_ramps_handrails_and_enforces_authorizes_motion_false():
    depth, k, tf = _render_ramp_scene(slope_pct=12.0)
    visual = [{'label': 'rampa', 'class_name': 'ramp', 'bbox': [0.1, 0.4, 0.9, 0.95], 'score': 0.85, 'authorizes_motion': True}]
    fused = fuse_perception_hypotheses(visual, [], depth=depth, k=k, transform=tf)
    assert fused['authorizes_motion'] is False
    assert len(fused['ramps']) == 1
    assert fused['ramps'][0]['nbr9050_ok'] is False
    assert fused['ramps'][0]['visual_corroborated'] is True
    assert fused['ramps'][0]['authorizes_motion'] is False
    assert fused['objects'][0]['authorizes_motion'] is False
    assert any(h['kind'] == 'steep_ramp' and h['authorizes_motion'] is False for h in fused['hazards'])


# ---------------------------------------------------------------------------
# 6. Mask-Aware Grounding, Preview Rendering & MappingService Hooks
# ---------------------------------------------------------------------------

def test_instance_patch_mask_aware_projection_eliminates_cluttered_bbox_confusion():
    # Two competing unconnected foreground surfaces inside ONE bounding box:
    # bbox-only instance_patch rejects ambiguity (returns None), while mask-aware
    # instance_patch cleanly isolates the target object at x = 2.0 m!
    rgb = np.full((120, 160, 3), 120, dtype=np.uint8)
    depth = np.full((120, 160), 4.5, dtype=np.float32)
    rgb[35:85, 38:72] = [210, 60, 85]
    rgb[35:85, 84:118] = [60, 180, 90]
    depth[35:85, 38:72] = 2.0
    depth[35:85, 84:118] = 2.9
    k = np.array([[100.0, 0.0, 80.0], [0.0, 100.0, 60.0], [0.0, 0.0, 1.0]])
    tf = np.array([[0.0, 0.0, 1.0, 0.0], [-1.0, 0.0, 0.0, 0.0], [0.0, -1.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]])
    shared_box = [0.19, 0.21, 0.79, 0.79]

    assert instance_patch(rgb, depth, k, tf, shared_box) is None

    target_mask = np.zeros((120, 160), dtype=bool)
    target_mask[35:85, 38:72] = True
    patch = instance_patch(rgb, depth, k, tf, shared_box, mask=target_mask)
    assert patch is not None
    assert patch['segmentation_method'] == 'open_vocab_seg_mask'
    assert patch['position'][0] == pytest.approx(2.0, abs=0.02)
    assert patch['semantic_class_verified'] is False


def test_instance_patch_polygon_mask_and_flat_wall_rejection():
    rgb = np.full((120, 160, 3), 120, dtype=np.uint8)
    depth = np.full((120, 160), 4.5, dtype=np.float32)
    rgb[35:85, 55:105] = [210, 60, 85]
    depth[35:85, 55:105] = 2.2
    k = np.array([[100.0, 0.0, 80.0], [0.0, 100.0, 60.0], [0.0, 0.0, 1.0]])
    tf = np.array([[0.0, 0.0, 1.0, 0.0], [-1.0, 0.0, 0.0, 0.0], [0.0, -1.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]])
    bbox = [0.25, 0.20, 0.75, 0.80]
    poly = [[55 / 160, 35 / 120], [105 / 160, 35 / 120], [105 / 160, 85 / 120], [55 / 160, 85 / 120]]

    patch = instance_patch(rgb, depth, k, tf, bbox, mask=poly)
    assert patch is not None
    assert patch['segmentation_method'] == 'open_vocab_seg_mask'
    assert patch['position'][0] == pytest.approx(2.2, abs=0.02)

    # Flat wall depth MUST still be rejected even with a mask!
    assert instance_patch(rgb, np.full_like(depth, 2.2), k, tf, bbox, mask=poly) is None


def test_annotate_renders_ramp_handrail_narrow_door_and_open_vocab_polygon_cleanly():
    rgb = np.full((240, 320, 3), 210, dtype=np.uint8)
    doors = [{
        'bbox': [0.2, 0.1, 0.5, 0.9], 'width_m': 0.70, 'narrow_door': True,
        'wheelchair_passable': False, 'human_blocking_doorway': True,
        'frame_outline': [[0.2, 0.9], [0.2, 0.1], [0.5, 0.1], [0.5, 0.9]],
    }]
    objects = [{
        'label': 'cadeira de rodas', 'score': 0.91, 'detector_model': 'yoloe-11s-seg',
        'bbox': [0.55, 0.35, 0.85, 0.85],
        'mask_polygon': [[0.58, 0.40], [0.82, 0.40], [0.80, 0.82], [0.56, 0.82]],
    }]
    ramps = [{'label': 'rampa', 'class_name': 'ramp', 'bbox': [0.1, 0.65, 0.9, 0.95], 'slope_pct': 8.33, 'nbr9050_ok': True, 'source': 'rgbd_geometric_fusion'}]
    handrails = [{'label': 'corrimão', 'class_name': 'handrail', 'bbox': [0.05, 0.35, 0.45, 0.45], 'height_m': 0.88, 'length_m': 1.8, 'source': 'rgbd_geometric_fusion'}]

    labels_drawn: list[str] = []
    orig_put_text = cv2.putText

    def _capture_text(img, text, *args, **kwargs):
        labels_drawn.append(text)
        return orig_put_text(img, text, *args, **kwargs)

    with patch('nara_detection_preview.cv2.putText', side_effect=_capture_text):
        jpeg = annotate(rgb, doors, objects, 3.5, ramps=ramps, handrails=handrails)

    assert jpeg is not None and jpeg.startswith(b'\xff\xd8')
    assert (rgb == 210).all()  # Never mutates input RGB
    joined = '\n'.join(labels_drawn)
    assert 'estreita (<0.80 m)' in joined
    assert 'pessoa no vao' in joined
    assert 'Rampa 8.3% | NBR 9050 OK' in joined
    assert 'Corrimao 0.88m (1.8m)' in joined
    assert 'cadeira de rodas? yoloe-11s-seg 91%' in joined


def test_mapping_service_uses_detector_factory_and_perception_v2_hook(monkeypatch):
    from nara_closed_doors import ClosedDoorObservations
    from nara_mapping import RGBDMap
    from nara_rgbd_mapping import MappingService
    from nara_visit_memory import VisitMemory

    depth, k, tf = _render_ramp_scene(slope_pct=12.0)
    rgb = np.full((240, 320, 3), 180, dtype=np.uint8)
    mask = np.zeros((240, 320), dtype=bool)
    mask[80:160, 100:200] = True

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
        detect=lambda *_a: [{'id': 'door-narrow', 'x': 2.5, 'y': 0.0, 'yaw': 0.0, 'width_m': 0.70, 'bbox': [0.3, 0.1, 0.6, 0.9], 'target_width_80_100_cm': False}],
        visual_candidates=[], blocked_frames=[], model=None, profile='edges', error=None,
    )
    service.object_preview_detector = SimpleNamespace(detect=lambda _rgb: [], model=None, error=None)
    service.object_detector = SimpleNamespace(
        detect=Mock(return_value=[{
            'label': 'cadeira', 'class_name': 'chair', 'bbox': [0.3, 0.3, 0.6, 0.7],
            'score': 0.90, 'source': 'open_vocab_seg', 'detector_model': 'yoloe-11s-seg',
            'open_vocab': True, 'mask': mask, 'authorizes_motion': False,
        }]),
        status={'state': 'ready', 'open_vocab': True},
    )

    pkt = (rgb, depth, k, tf, 5.0, time.monotonic())
    cap = {'x': 0.0, 'y': 0.0, 'yaw': 0.0, 'frame_id': 'map', 'stamp_s': 5.0}

    # _perception_detect keeps mask in state['detector_proposals'] but strips raw numpy from JSON preview cache
    det_state = {'generation': 1, 'capture': cap, 'packet': pkt}
    service._perception_detect(det_state)
    assert isinstance(det_state['detector_proposals'][0]['mask'], np.ndarray)
    cached_obj = service._cached_cognitive_objects['objects'][0]
    assert 'mask' not in cached_obj and cached_obj['has_mask'] is True
    json.dumps(cached_obj)  # Strictly JSON-serializable

    # _detect_doors triggers Perception v2 fusion when enabled, attaching ramps/hazards/narrow-door tags
    monkeypatch.setenv('NARA_PERCEPTION_V2_FUSION', '1')
    service._detect_doors(pkt, cap, service.memory, 1)
    assert service.detection_preview is not None
    pv2 = service.detection_preview['perception_v2']
    assert pv2['authorizes_motion'] is False
    assert len(pv2['ramps']) == 1 and pv2['ramps'][0]['nbr9050_ok'] is False
    assert any(h['kind'] == 'narrow_door' for h in pv2['hazards'])
    assert any(h['kind'] == 'steep_ramp' for h in pv2['hazards'])
    assert service.detection_preview['doors'][0]['wheelchair_passable'] is False
    json.dumps(pv2)  # Strictly JSON-serializable


def test_export_yoloe_tensorrt_script_dry_run_and_onnx_dry_run():
    script = REPO_ROOT / 'tools/export_yoloe_tensorrt.sh'
    assert script.is_file()

    # Syntax check
    syntax = subprocess.run(['bash', '-n', str(script)], capture_output=True, text=True, check=False)
    assert syntax.returncode == 0, syntax.stderr

    # Default FP16 TensorRT dry-run
    trt_run = subprocess.run(['bash', str(script), '--dry-run'], capture_output=True, text=True, check=False)
    assert trt_run.returncode == 0, trt_run.stderr
    trt_plan = json.loads(trt_run.stdout)
    assert trt_plan['mode'] == 'dry_run'
    assert trt_plan['formats'] == ['engine']
    assert trt_plan['half'] is True
    assert trt_plan['prompt_free_prebaked_classes'] is True
    assert trt_plan['classes'] == list(WHEELCHAIR_OPEN_VOCAB)
    assert trt_plan['expected_artifacts'][0].endswith('.engine')

    # ONNX fallback dry-run
    onnx_run = subprocess.run(['bash', str(script), '--onnx', '--dry-run'], capture_output=True, text=True, check=False)
    assert onnx_run.returncode == 0, onnx_run.stderr
    onnx_plan = json.loads(onnx_run.stdout)
    assert onnx_plan['formats'] == ['onnx']
    assert onnx_plan['device'] == 'cpu'
    assert onnx_plan['expected_artifacts'][0].endswith('.onnx')

    # --format both exports onnx BEFORE engine and reloads clean pre-baked model per format
    both_run = subprocess.run(['bash', str(script), '--format', 'both', '--dry-run'], capture_output=True, text=True, check=False)
    assert both_run.returncode == 0, both_run.stderr
    both_plan = json.loads(both_run.stdout)
    assert both_plan['formats'] == ['onnx', 'engine']
    assert '_load_prebaked_yoloe()' in script.read_text(encoding='utf-8')


# ---------------------------------------------------------------------------
# 7. Adversarial Review Regression Tests (P0/P1/P2 Hardening)
# ---------------------------------------------------------------------------

def test_rgbd_map_add_proposals_uses_mask_and_rejects_flat_wall_open_vocab_seg():
    from nara_mapping import RGBDMap

    # Bimodal cluttered bbox: target at x = 2.0 m, competing distractor at x = 2.9 m
    rgb = np.full((120, 160, 3), 120, dtype=np.uint8)
    depth = np.full((120, 160), 4.5, dtype=np.float32)
    rgb[35:85, 38:72] = [210, 60, 85]
    rgb[35:85, 84:118] = [60, 180, 90]
    depth[35:85, 38:72] = 2.0
    depth[35:85, 84:118] = 2.9
    k = np.array([[100.0, 0.0, 80.0], [0.0, 100.0, 60.0], [0.0, 0.0, 1.0]])
    tf = np.array([[0.0, 0.0, 1.0, 0.0], [-1.0, 0.0, 0.0, 0.0], [0.0, -1.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]])
    shared_box = [0.19, 0.21, 0.79, 0.79]
    target_mask = np.zeros((120, 160), dtype=bool)
    target_mask[35:85, 38:72] = True

    mapping = RGBDMap()
    added = mapping.add_proposals(
        [{'label': 'cadeira', 'bbox': shared_box, 'score': 0.92, 'source': 'open_vocab_seg', 'mask': target_mask}],
        depth, k, tf, 'yoloe-11s-seg', 'map', 1.0, rgb=rgb,
    )
    assert len(added) == 1
    assert added[0]['x'] == pytest.approx(2.0, abs=0.03)
    assert added[0]['semantic_status'] == 'detector_proposal'
    assert added[0]['instance_evidence'][0]['segmentation_method'] == 'open_vocab_seg_mask'

    # Polygon fallback works even after binary mask is stripped
    poly = [[38 / 160, 35 / 120], [72 / 160, 35 / 120], [72 / 160, 85 / 120], [38 / 160, 85 / 120]]
    mapping_poly = RGBDMap()
    added_poly = mapping_poly.add_proposals(
        [{'label': 'cadeira', 'bbox': shared_box, 'score': 0.90, 'source': 'open_vocab_seg', 'mask_polygon': poly}],
        depth, k, tf, 'yoloe-11s-seg', 'map', 1.0, rgb=rgb,
    )
    assert len(added_poly) == 1 and added_poly[0]['x'] == pytest.approx(2.0, abs=0.03)

    # Flat wall open_vocab_seg proposal MUST NOT bypass instance_patch rejection!
    flat_depth = np.full((120, 160), 2.5, dtype=np.float32)
    mapping_wall = RGBDMap()
    wall_added = mapping_wall.add_proposals(
        [{'label': 'cadeira', 'bbox': shared_box, 'score': 0.95, 'source': 'open_vocab_seg', 'mask': target_mask}],
        flat_depth, k, tf, 'yoloe-11s-seg', 'map', 1.0, rgb=rgb,
    )
    assert wall_added == []
    assert mapping_wall.objects == []


def test_perception_store_and_finish_strip_ndarray_masks_for_visit_memory_persist_and_snapshot(tmp_path):
    from nara_closed_doors import ClosedDoorObservations
    from nara_mapping import RGBDMap
    from nara_perception_events import PerceptionEvents
    from nara_rgbd_mapping import MappingService, Observations
    from nara_visit_memory import VisitMemory

    rgb = np.full((120, 160, 3), 120, dtype=np.uint8)
    depth = np.full((120, 160), 4.5, dtype=np.float32)
    rgb[35:85, 55:105] = [210, 60, 85]
    depth[35:85, 55:105] = 2.0
    k = np.array([[100.0, 0.0, 80.0], [0.0, 100.0, 60.0], [0.0, 0.0, 1.0]])
    tf = np.array([[0.0, 0.0, 1.0, 0.0], [-1.0, 0.0, 0.0, 0.0], [0.0, -1.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]])
    mask = np.zeros((120, 160), dtype=bool)
    mask[35:85, 55:105] = True
    poly = [[55 / 160, 35 / 120], [105 / 160, 35 / 120], [105 / 160, 85 / 120], [55 / 160, 85 / 120]]

    memory = VisitMemory(tmp_path / 'observations.json', 'map-mask-test')
    target_map = RGBDMap()
    service = MappingService.__new__(MappingService)
    service.lock = threading.RLock()
    service.generation = 1
    service.suspended = False
    service.fixed_frame = 'map'
    service.slam_poses = {}
    service.closed_doors = ClosedDoorObservations()
    service.status = {}
    service.visual_observation = None
    service.map = target_map
    service.memory = memory
    service.events = PerceptionEvents()
    service.packet = (rgb, depth, k, tf, 1.0, time.monotonic())
    service.persistence_status = {'localization': 'current_session'}
    service.slam_continuity = {}
    service.metric_continuity = {}
    service.door_opening_evidence = {}
    service.optimized_cloud = None
    service.surface = SimpleNamespace(snapshot=lambda *_a, **_kw: {})
    service.save = Mock()
    service._persist_focused_door_verdict = Mock(return_value=None)

    capture = {'x': 0.0, 'y': 0.0, 'yaw': 0.0, 'frame_id': 'map', 'stamp_s': 1.0}
    pending = memory.add(
        capture,
        {'room_type': 'desconhecido', 'description': 'Pendente.', 'analysis_status': 'pending'},
        [], '', 'yoloe-11s-seg', 1.0,
    )
    raw_proposal = {
        'label': 'cadeira', 'class_name': 'chair', 'bbox': [0.28, 0.22, 0.72, 0.78],
        'score': 0.93, 'source': 'open_vocab_seg', 'detector_model': 'yoloe-11s-seg',
        'open_vocab': True, 'mask': mask, 'mask_polygon': poly, 'authorizes_motion': False,
    }
    state = {
        'generation': 1,
        'started': time.monotonic(),
        'packet': service.packet,
        'model': 'yoloe-11s-seg',
        'capture': capture,
        'memory': memory,
        'target_map': target_map,
        'keyframe_id': pending['id'],
        'observations': Observations(room_type='desconhecido', description='Cadeira segmentada.', objects=[], doors=[]),
        'proposals': [raw_proposal],
        'door_proposals': [],
        'encoded': b'jpeg-bytes',
        'analysis_status': 'detector_only',
        'output': {},
    }

    service._perception_store(state)
    service._perception_finish(state)

    assert len(target_map.objects) == 1
    assert target_map.objects[0]['x'] == pytest.approx(2.0, abs=0.03)
    assert (tmp_path / 'observations.json').is_file()
    persisted_json = json.loads((tmp_path / 'observations.json').read_text(encoding='utf-8'))
    assert persisted_json['keyframes'][0]['proposals'][0]['has_mask'] is True
    assert 'mask' not in persisted_json['keyframes'][0]['proposals'][0]
    assert persisted_json['keyframes'][0]['proposals'][0]['mask_polygon'] == poly
    json.dumps(memory.snapshot())
    json.dumps(service.visual_observation)
    json.dumps(service.snapshot())
    assert service.visual_observation['proposals'][0]['has_mask'] is True
    assert 'mask' not in service.visual_observation['proposals'][0]


def test_fuse_perception_hypotheses_falls_back_to_mask_polygon_when_binary_mask_stripped():
    h, w = 240, 320
    depth = np.full((h, w), 5.20, dtype=np.float32)
    mask_u8 = np.zeros((h, w), dtype=np.uint8)
    poly_px = np.array([[130, 60], [170, 60], [170, 180], [130, 180]], dtype=np.int32)
    cv2.fillPoly(mask_u8, [poly_px], 1)
    depth[mask_u8.astype(bool)] = 1.80
    poly_norm = [[130 / w, 60 / h], [170 / w, 60 / h], [170 / w, 180 / h], [130 / w, 180 / h]]

    cached_det = {
        'label': 'pessoa', 'class_name': 'person',
        'bbox': [70 / w, 50 / h, 240 / w, 190 / h],
        'score': 0.91, 'has_mask': True, 'mask_polygon': poly_norm,
    }
    fused = fuse_perception_hypotheses([cached_det], [], depth=depth)
    obj = fused['objects'][0]
    assert obj['depth_stats']['used_mask'] is True
    assert obj['depth_m'] == pytest.approx(1.80, abs=0.02)


def test_detect_handrails_rgbd_rejects_flat_wall_with_stereo_nan_dropouts():
    # Textureless flat 2.3 m wall with horizontal stereo NaN dropout bands above & below z~0.88 m
    k, tf = _camera_rig(width=320, height=240, cam_pos=(0.0, 0.0, 0.95), pitch_deg=0.0)
    depth = np.full((240, 320), 2.30, dtype=np.float32)
    depth[118:124, :] = np.nan
    depth[130:136, :] = np.nan
    assert detect_handrails_rgbd(depth, k, tf) == []


def test_detect_ramp_plane_rgbd_descending_ramps_and_dropoff_rejection():
    # Descending -8.33% NBR 9050 limit ramp -> detected, nbr9050_ok=True, direction='descending'
    d_ok, k_ok, tf_ok = _render_ramp_scene(slope_pct=-NBR9050_MAX_SLOPE_PCT, pitch_deg=18.0, noise_std_m=0.002)
    ramp_ok = detect_ramp_plane_rgbd(d_ok, k_ok, tf_ok)
    assert ramp_ok is not None
    assert ramp_ok['direction'] == 'descending'
    assert ramp_ok['slope_pct'] == pytest.approx(8.33, abs=0.35)
    assert ramp_ok['signed_slope_pct'] == pytest.approx(-8.33, abs=0.35)
    assert ramp_ok['nbr9050_ok'] is True
    assert ramp_ok['authorizes_motion'] is False

    # Descending -12.0% steep ramp (runaway/tip-over hazard!) -> detected, nbr9050_ok=False
    d_steep, k_st, tf_st = _render_ramp_scene(slope_pct=-12.0, pitch_deg=20.0, noise_std_m=0.003)
    ramp_steep = detect_ramp_plane_rgbd(d_steep, k_st, tf_st)
    assert ramp_steep is not None
    assert ramp_steep['direction'] == 'descending'
    assert ramp_steep['slope_pct'] == pytest.approx(12.0, abs=0.5)
    assert ramp_steep['nbr9050_ok'] is False

    # Sheer vertical drop-off step (flat z=0.0 upper floor -> flat z=-0.45 m lower floor) -> rejected!
    h, w = 240, 320
    k_c, tf_c = _camera_rig(width=w, height=h, pitch_deg=20.0)
    rays, orig = _camera_rays(w, h, k_c, tf_c)
    t_up = np.where(rays[..., 2] < -1e-6, (0.0 - orig[2]) / np.where(rays[..., 2] < -1e-6, rays[..., 2], -1.0), np.inf)
    p_up = orig + np.where(np.isfinite(t_up), t_up, 0.0)[..., None] * rays
    t_up = np.where(p_up[..., 0] <= 2.2, t_up, np.inf)
    t_lo = np.where(rays[..., 2] < -1e-6, (-0.45 - orig[2]) / np.where(rays[..., 2] < -1e-6, rays[..., 2], -1.0), np.inf)
    p_lo = orig + np.where(np.isfinite(t_lo), t_lo, 0.0)[..., None] * rays
    t_lo = np.where(p_lo[..., 0] >= 2.2, t_lo, np.inf)
    t_step = np.minimum(t_up, t_lo)
    depth_step = np.where((t_step > 0.25) & (t_step < 7.0), t_step, np.nan).astype(np.float32)
    assert detect_ramp_plane_rgbd(depth_step, k_c, tf_c) is None

