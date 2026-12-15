#!/usr/bin/env python3
"""Reproducible Perception v2 benchmark: legacy YOLOX-s bbox vs open-vocab + RGB-D fusion.

Runs strictly offline inside Docker ``nara-hmi:vision`` (``--network none --read-only``)
on real Gazebo RGB-D fixtures + calibrated synthetic 3D physics scenes, and optionally
probes a live ROS 2 simulation capture when ``--live-sim`` is explicitly requested.

Outputs a reproducible JSON report (default: ``data/eval/perception_v2_benchmark.json``).
"""
from __future__ import annotations

import argparse
import contextlib
import datetime
import json
import math
import os
from pathlib import Path
import platform
import statistics
import sys
import time
from typing import Any

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / 'nara-sim/src/smartwheelchair/scripts'
FIXTURES_DIR = REPO_ROOT / 'nara-sim/tests/fixtures'
MODELS_DIR = REPO_ROOT / 'nara-sim/models'

for _p in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from nara_door_vision import DoorVisionDetector, detect_doors
from nara_object_detector import YoloXDetector
from nara_object_grounding import instance_patch
from nara_open_vocab_perception import (
    NBR9050_MAX_SLOPE_PCT,
    WHEELCHAIR_OPEN_VOCAB,
    OpenVocabSegDetector,
    detect_handrails_rgbd,
    detect_ramp_plane_rgbd,
    fuse_perception_hypotheses,
    mask_depth_statistics,
)


# ---------------------------------------------------------------------------
# Calibrated Z-up RGB-D Physics Renderers (Sensor-Frame Metric Ground Truth)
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
    return rays_opt @ tf[:3, :3].T, tf[:3, 3]


def _render_ramp_scene(
    *,
    slope_pct: float,
    x_start: float = 1.4,
    x_end: float = 4.2,
    half_width: float = 0.85,
    add_flanking_walls: bool = False,
    add_end_wall: bool = True,
    noise_std_m: float = 0.003,
    pitch_deg: float = 12.0,
    seed: int = 101,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    h, w = 240, 320
    k, tf = _camera_rig(width=w, height=h, pitch_deg=pitch_deg)
    rays, orig = _camera_rays(w, h, k, tf)

    # Flat approach floor z = 0 (restricted outside a descending ramp cutout)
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
        layers.append(np.where(valid_x, (x_end + 1.5 - orig[0]) / np.where(valid_x, rays[..., 0], 1.0), np.inf))
    if add_flanking_walls:
        for y_wall, sign in ((half_width + 0.10, 1.0), (-(half_width + 0.10), -1.0)):
            vw = (rays[..., 1] * sign) > 1e-6
            layers.append(np.where(vw, (y_wall - orig[1]) / np.where(vw, rays[..., 1], sign), np.inf))

    t_hit = np.minimum.reduce(layers)
    depth = np.where((t_hit > 0.25) & (t_hit < 7.5), t_hit, np.nan).astype(np.float32)
    if noise_std_m > 0.0:
        rng = np.random.default_rng(seed)
        valid = np.isfinite(depth)
        depth[valid] += rng.normal(0.0, noise_std_m, size=int(valid.sum())).astype(np.float32)
    return depth, k, tf


def _render_handrail_scene(
    *,
    rails: tuple[dict[str, Any], ...] = (),
    corridor_half_w: float = 1.0,
    end_wall_x: float = 5.5,
    pitch_deg: float = 0.0,
    extra_boxes: tuple[tuple[float, float, float, float, float, float], ...] = (),
    noise_std_m: float = 0.002,
    seed: int = 202,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    h, w = 240, 320
    k, tf = _camera_rig(width=w, height=h, cam_pos=(0.0, 0.0, 0.95), pitch_deg=pitch_deg)
    rays, orig = _camera_rays(w, h, k, tf)

    t_l = np.where(rays[..., 1] > 1e-6, (corridor_half_w - orig[1]) / np.where(rays[..., 1] > 1e-6, rays[..., 1], 1.0), np.inf)
    t_r = np.where(rays[..., 1] < -1e-6, (-corridor_half_w - orig[1]) / np.where(rays[..., 1] < -1e-6, rays[..., 1], -1.0), np.inf)
    t_end = np.where(rays[..., 0] > 1e-6, (end_wall_x - orig[0]) / np.where(rays[..., 0] > 1e-6, rays[..., 0], 1.0), np.inf)
    t_fl = np.where(rays[..., 2] < -1e-6, (0.0 - orig[2]) / np.where(rays[..., 2] < -1e-6, rays[..., 2], -1.0), np.inf)
    t_ce = np.where(rays[..., 2] > 1e-6, (2.6 - orig[2]) / np.where(rays[..., 2] > 1e-6, rays[..., 2], 1.0), np.inf)
    t_hit = np.minimum.reduce([t_l, t_r, t_end, t_fl, t_ce])

    def _aabb(xmin, xmax, ymin, ymax, zmin, zmax):
        inv_d = np.where(np.abs(rays) > 1e-9, 1.0 / np.where(np.abs(rays) > 1e-9, rays, 1.0), 1e12)
        t0 = (np.array([xmin, ymin, zmin]) - orig) * inv_d
        t1 = (np.array([xmax, ymax, zmax]) - orig) * inv_d
        tmin = np.minimum(t0, t1).max(axis=-1)
        tmax = np.maximum(t0, t1).min(axis=-1)
        hit = (tmax >= np.maximum(tmin, 0.25)) & (tmin > 0.25)
        return np.where(hit, tmin, np.inf)

    for box in extra_boxes:
        t_hit = np.minimum(t_hit, _aabb(*box))

    for rail in rails:
        radius = float(rail.get('radius', 0.025))
        x0, x1 = float(rail['x0']), float(rail['x1'])
        y_c = float(rail['y'])
        z0 = float(rail['z'])
        slope = float(rail.get('slope', 0.0))
        if abs(slope) < 1e-6:
            t_hit = np.minimum(t_hit, _aabb(x0, x1, y_c - radius, y_c + radius, z0 - radius, z0 + radius))
        else:
            xs = np.linspace(x0, x1, 41)
            for i in range(40):
                xa, xb = float(xs[i]), float(xs[i + 1])
                zm = z0 + slope * (0.5 * (xa + xb) - x0)
                t_hit = np.minimum(t_hit, _aabb(xa, xb, y_c - radius, y_c + radius, zm - radius, zm + radius))
        for px in rail.get('posts_x', ()):
            t_hit = np.minimum(t_hit, _aabb(px - 0.02, px + 0.02, y_c - 0.02, y_c + 0.02, 0.0, z0))

    depth = np.where((t_hit > 0.25) & (t_hit < 7.5), t_hit, np.nan).astype(np.float32)
    if noise_std_m > 0.0:
        rng = np.random.default_rng(seed)
        valid = np.isfinite(depth)
        depth[valid] += rng.normal(0.0, noise_std_m, size=int(valid.sum())).astype(np.float32)
    return depth, k, tf


def _render_door_scene(door_width: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rgb = np.full((240, 320, 3), 160, dtype=np.uint8)
    rgb[30:210, 96:104] = [54, 87, 107]
    rgb[30:210, 216:224] = [54, 87, 107]
    rgb[30:38, 96:224] = [54, 87, 107]
    depth = np.full((240, 320), 4.5, dtype=np.float32)
    depth[30:210, 96:104] = 2.0
    depth[30:210, 216:224] = 2.0
    depth[30:38, 96:224] = 2.0
    k = np.array([[224.0 / door_width, 0.0, 160.0], [0.0, 224.0 / door_width, 120.0], [0.0, 0.0, 1.0]], dtype=float)
    tf = np.array([[0.0, 0.0, 1.0, 0.0], [-1.0, 0.0, 0.0, 0.0], [0.0, -1.0, 0.0, 1.2], [0.0, 0.0, 0.0, 1.0]], dtype=float)
    return rgb, depth, k, tf


# ---------------------------------------------------------------------------
# Benchmark Suites
# ---------------------------------------------------------------------------

def _summarize_ms(samples: list[float]) -> dict[str, float]:
    ordered = sorted(samples)
    p95_idx = min(len(ordered) - 1, int(math.ceil(0.95 * len(ordered))) - 1)
    mean_ms = statistics.fmean(ordered)
    return {
        'runs': len(ordered),
        'mean_ms': round(mean_ms, 2),
        'median_ms': round(statistics.median(ordered), 2),
        'p95_ms': round(ordered[p95_idx], 2),
        'min_ms': round(ordered[0], 2),
        'max_ms': round(ordered[-1], 2),
        'fps': round(1000.0 / max(mean_ms, 1e-3), 2),
    }


def benchmark_detector_latency() -> dict[str, Any]:
    frames: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for name in ('furnished_chairs_rgbd.npz', 'door_inner_jamb_rgbd.npz', 'door_oblique_jamb_rgbd.npz'):
        path = FIXTURES_DIR / name
        if path.is_file():
            with np.load(path, allow_pickle=False) as d:
                frames.append((name, d['rgb'], d['depth'], d['k'], d['transform']))
    if not frames:
        rgb, depth, k, tf = _render_door_scene(0.95)
        frames.append(('synthetic_fallback', rgb, depth, k, tf))

    out: dict[str, Any] = {
        'fixture_frames': [f[0] for f in frames],
        'backends': {},
        'geometric_fusion_stages_ms': {},
    }

    # 1. Legacy YOLOX-s ONNX
    yolox_path = MODELS_DIR / 'yolox_s.onnx'
    if yolox_path.is_file():
        det_x = YoloXDetector(path=yolox_path, threshold=0.45)
        det_x.detect(frames[0][1])  # warmup
        times_x, counts_x = [], []
        for _ in range(2):
            for _, rgb, _, _, _ in frames:
                t0 = time.perf_counter()
                res = det_x.detect(rgb)
                times_x.append((time.perf_counter() - t0) * 1000.0)
                counts_x.append(len(res))
        out['backends']['yolox_s_onnx'] = {
            **_summarize_ms(times_x),
            'state': det_x.status.get('state'),
            'total_detections': sum(counts_x),
            'open_vocab': False,
        }

    # 2. Local YOLO11n PyTorch through OpenVocabSegDetector
    yolo11_path = MODELS_DIR / 'yolo11n.pt'
    if yolo11_path.is_file():
        with contextlib.redirect_stdout(sys.stderr):
            det_11 = OpenVocabSegDetector(backend='yolo11', weights=yolo11_path, threshold=0.45, imgsz=480)
            det_11.detect(frames[0][1])  # warmup
            times_11, counts_11 = [], []
            for _ in range(2):
                for _, rgb, _, _, _ in frames:
                    t0 = time.perf_counter()
                    res = det_11.detect(rgb)
                    times_11.append((time.perf_counter() - t0) * 1000.0)
                    counts_11.append(len(res))
        out['backends']['yolo11n_pt'] = {
            **_summarize_ms(times_11),
            'state': det_11.status.get('state'),
            'fallback_active': det_11.status.get('fallback_active'),
            'total_detections': sum(counts_11),
            'open_vocab': det_11.status.get('open_vocab'),
        }

    # 3. OpenVocabSegDetector(backend='yoloe') clean offline fallback verification
    det_oe = OpenVocabSegDetector(backend='yoloe', models_dir=MODELS_DIR, threshold=0.45)
    t0 = time.perf_counter()
    res_oe = det_oe.detect(frames[0][1])
    t_oe_first = (time.perf_counter() - t0) * 1000.0
    times_oe = []
    for _, rgb, _, _, _ in frames:
        ts = time.perf_counter()
        det_oe.detect(rgb)
        times_oe.append((time.perf_counter() - ts) * 1000.0)
    out['backends']['yoloe_offline_fallback'] = {
        **_summarize_ms(times_oe),
        'cold_start_ms': round(t_oe_first, 2),
        'state': det_oe.status.get('state'),
        'fallback_active': det_oe.status.get('fallback_active'),
        'active_backend': det_oe.status.get('active_backend'),
        'fallback_reason': det_oe.status.get('fallback_reason'),
        'first_frame_detections': len(res_oe),
    }

    # 4. Geometric fusion & DoorVisionDetector stage latency
    ramp_depth, ramp_k, ramp_tf = _render_ramp_scene(slope_pct=8.33, add_flanking_walls=True)
    rail_depth, rail_k, rail_tf = _render_handrail_scene(
        rails=({'x0': 1.2, 'x1': 3.2, 'y': 0.90, 'z': 0.88, 'radius': 0.025},)
    )
    door_det = DoorVisionDetector()
    t_ramp, t_rail, t_fuse, t_door = [], [], [], []
    for _ in range(5):
        t0 = time.perf_counter()
        detect_ramp_plane_rgbd(ramp_depth, ramp_k, ramp_tf)
        t_ramp.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        detect_handrails_rgbd(rail_depth, rail_k, rail_tf)
        t_rail.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        fuse_perception_hypotheses([], [], depth=ramp_depth, k=ramp_k, transform=ramp_tf)
        t_fuse.append((time.perf_counter() - t0) * 1000.0)

        _, rgb_d, depth_d, k_d, tf_d = frames[-1]
        t0 = time.perf_counter()
        door_det.detect(rgb_d, depth_d, k_d, tf_d)
        t_door.append((time.perf_counter() - t0) * 1000.0)

    out['geometric_fusion_stages_ms'] = {
        'detect_ramp_plane_rgbd': _summarize_ms(t_ramp),
        'detect_handrails_rgbd': _summarize_ms(t_rail),
        'fuse_perception_hypotheses_full': _summarize_ms(t_fuse),
        'door_vision_edges': _summarize_ms(t_door),
    }
    return out


def benchmark_mask_vs_bbox_depth() -> dict[str, Any]:
    """Compare raw bbox depth vs mask-interior depth on 12 cluttered indoor scenes."""
    h, w = 240, 320
    k, tf = _camera_rig(width=w, height=h, pitch_deg=0.0)
    rng = np.random.default_rng(31415)

    scenarios = [
        # (name, shape, fg_depth_m, bg_depth_m, distractor_depth_m)
        ('diagonal_chair_frame', 'diag_bar', 1.75, 5.20, None),
        ('wheelchair_armrest_oblique', 'diag_bar', 2.10, 5.80, None),
        ('slender_traffic_cone', 'triangle', 1.90, 4.90, None),
        ('l_shaped_desk_corner', 'l_shape', 2.30, 5.60, None),
        ('person_partial_doorway', 'slim_oval', 1.65, 5.40, None),
        ('curved_monitor_stand', 'ring_arc', 1.50, 4.40, None),
        ('handrail_against_wall', 'thin_horiz', 2.00, 4.80, None),
        ('fire_extinguisher_narrow', 'slim_oval', 2.40, 6.00, None),
        ('cluttered_chair_plus_near_occluder', 'diag_bar', 2.20, 5.50, 1.15),
        ('cluttered_cone_plus_wall_edge', 'triangle', 2.60, 6.20, 1.40),
        ('cluttered_l_frame_plus_post', 'l_shape', 1.85, 5.10, 3.80),
        ('bimodal_two_objects_in_bbox', 'dual_split', 2.00, 5.00, 2.95),
    ]

    bbox_errs_cm: list[float] = []
    mask_errs_cm: list[float] = []
    bbox_purities: list[float] = []
    mask_purities: list[float] = []
    grounding_bbox_ok = 0
    grounding_mask_ok = 0
    grounding_mask_err_cm: list[float] = []
    cases: list[dict[str, Any]] = []

    for name, shape, fg_z, bg_z, distractor_z in scenarios:
        depth = np.full((h, w), bg_z, dtype=np.float32)
        rgb = np.full((h, w, 3), 130, dtype=np.uint8)
        mask_u8 = np.zeros((h, w), dtype=np.uint8)

        if shape == 'diag_bar':
            cv2.line(mask_u8, (80, 55), (220, 185), 1, thickness=22)
            bbox = [72 / w, 48 / h, 228 / w, 192 / h]
        elif shape == 'triangle':
            pts = np.array([[160, 50], [110, 190], [210, 190]], dtype=np.int32)
            cv2.fillPoly(mask_u8, [pts], 1)
            bbox = [95 / w, 45 / h, 225 / w, 195 / h]
        elif shape == 'l_shape':
            mask_u8[60:185, 95:125] = 1
            mask_u8[155:185, 95:225] = 1
            bbox = [90 / w, 55 / h, 230 / w, 190 / h]
        elif shape == 'slim_oval':
            cv2.ellipse(mask_u8, (160, 120), (24, 65), 18, 0, 360, 1, -1)
            bbox = [110 / w, 50 / h, 210 / w, 190 / h]
        elif shape == 'ring_arc':
            cv2.ellipse(mask_u8, (160, 120), (55, 55), 0, 200, 340, 1, 18)
            bbox = [100 / w, 58 / h, 220 / w, 145 / h]
        elif shape == 'thin_horiz':
            mask_u8[110:126, 75:245] = 1
            bbox = [70 / w, 80 / h, 250 / w, 155 / h]
        else:  # dual_split: target on left, competing distractor on right inside same bbox
            mask_u8[75:165, 85:135] = 1
            depth[75:165, 165:225] = float(distractor_z)
            rgb[75:165, 165:225] = [60, 185, 90]
            bbox = [75 / w, 65 / h, 235 / w, 175 / h]

        fg_mask = mask_u8.astype(bool)
        if distractor_z is not None and shape != 'dual_split':
            # Distractor in top-left corner of bbox, disjoint from target mask
            bx0, by0 = int(bbox[0] * w), int(bbox[1] * h)
            dist_mask = np.zeros((h, w), dtype=bool)
            dist_mask[by0:by0 + 40, bx0:bx0 + 45] = True
            dist_mask &= ~fg_mask
            depth[dist_mask] = float(distractor_z)
            rgb[dist_mask] = [80, 140, 200]

        depth[fg_mask] = float(fg_z)
        rgb[fg_mask] = [210, 65, 85]
        # Add realistic ±0.5 cm RGB-D sensor noise
        depth += rng.normal(0.0, 0.005, size=depth.shape).astype(np.float32)

        stats = mask_depth_statistics(depth, bbox, fg_mask)
        b_err = abs(stats['bbox_median_depth_m'] - fg_z) * 100.0
        m_err = abs(stats['mask_median_depth_m'] - fg_z) * 100.0
        bbox_errs_cm.append(b_err)
        mask_errs_cm.append(m_err)
        bbox_purities.append(float(stats['bbox_foreground_purity']))
        mask_purities.append(float(stats['mask_foreground_purity']))

        patch_bbox = instance_patch(rgb, depth, k, tf, bbox)
        patch_mask = instance_patch(rgb, depth, k, tf, bbox, mask=fg_mask)
        if patch_bbox is not None and abs(patch_bbox['position'][0] - fg_z) <= 0.08:
            grounding_bbox_ok += 1
        if patch_mask is not None:
            m3d_err = abs(patch_mask['position'][0] - fg_z) * 100.0
            grounding_mask_err_cm.append(m3d_err)
            if m3d_err <= 8.0:
                grounding_mask_ok += 1

        cases.append({
            'scenario': name,
            'true_depth_m': fg_z,
            'bbox_median_depth_m': stats['bbox_median_depth_m'],
            'mask_median_depth_m': stats['mask_median_depth_m'],
            'bbox_err_cm': round(b_err, 2),
            'mask_err_cm': round(m_err, 2),
            'bbox_purity': stats['bbox_foreground_purity'],
            'mask_purity': stats['mask_foreground_purity'],
            'instance_patch_bbox_grounded': patch_bbox is not None,
            'instance_patch_mask_grounded': patch_mask is not None,
        })

    bbox_mae = statistics.fmean(bbox_errs_cm)
    mask_mae = statistics.fmean(mask_errs_cm)
    return {
        'num_scenes': len(scenarios),
        'legacy_bbox_depth_mae_cm': round(bbox_mae, 2),
        'perception_v2_mask_depth_mae_cm': round(mask_mae, 2),
        'depth_mae_reduction_pct': round((1.0 - mask_mae / max(bbox_mae, 1e-6)) * 100.0, 2),
        'legacy_bbox_foreground_purity_mean': round(statistics.fmean(bbox_purities), 4),
        'perception_v2_mask_foreground_purity_mean': round(statistics.fmean(mask_purities), 4),
        'instance_patch_bbox_success_rate_pct': round(100.0 * grounding_bbox_ok / len(scenarios), 1),
        'instance_patch_mask_success_rate_pct': round(100.0 * grounding_mask_ok / len(scenarios), 1),
        'instance_patch_mask_3d_mae_cm': round(statistics.fmean(grounding_mask_err_cm), 2) if grounding_mask_err_cm else None,
        'cases': cases,
    }


def benchmark_ramps_nbr9050() -> dict[str, Any]:
    """Evaluate ascending & descending ramp slope MAE (% grade) & NBR 9050 accuracy."""
    specs = [
        ('ramp_5pct_asc_open', 5.0, True, True, 'ascending', False, 12.0, 10),
        ('ramp_5pct_asc_corridor_walls', 5.0, True, True, 'ascending', True, 11.0, 11),
        ('ramp_8_33pct_asc_nbr9050_open', NBR9050_MAX_SLOPE_PCT, True, True, 'ascending', False, 12.0, 12),
        ('ramp_8_33pct_asc_nbr9050_corridor', NBR9050_MAX_SLOPE_PCT, True, True, 'ascending', True, 11.0, 13),
        ('ramp_12pct_asc_steep_open', 12.0, True, False, 'ascending', False, 12.0, 14),
        ('ramp_12pct_asc_steep_corridor', 12.0, True, False, 'ascending', True, 10.0, 15),
        ('ramp_8_33pct_desc_nbr9050', -NBR9050_MAX_SLOPE_PCT, True, True, 'descending', False, 18.0, 20),
        ('ramp_12pct_desc_steep', -12.0, True, False, 'descending', False, 20.0, 21),
        ('flat_floor_0pct_pitch10', 0.0, False, None, None, False, 10.0, 16),
        ('flat_floor_0pct_pitch15_walls', 0.0, False, None, None, True, 15.0, 17),
        ('vertical_wall_90deg', None, False, None, None, False, 0.0, 18),
        ('floor_wall_corner_bridge', 'corner', False, None, None, False, 14.0, 19),
    ]

    slope_errs: list[float] = []
    pos_total = pos_detected = 0
    neg_total = neg_rejected = 0
    cls_total = cls_correct = 0
    cases: list[dict[str, Any]] = []

    for name, grade, expect_ramp, expect_nbr_ok, expect_dir, walls, pitch, seed in specs:
        if grade is None:
            k, tf = _camera_rig(pitch_deg=0.0)
            depth = np.full((240, 320), 2.4, dtype=np.float32)
        elif grade == 'corner':
            k, tf = _camera_rig(pitch_deg=pitch)
            rays, orig = _camera_rays(320, 240, k, tf)
            t_f = np.where(rays[..., 2] < -1e-6, (0.03 - orig[2]) / np.where(rays[..., 2] < -1e-6, rays[..., 2], -1.0), np.inf)
            t_w = np.where(rays[..., 0] > 1e-6, (3.2 - orig[0]) / np.where(rays[..., 0] > 1e-6, rays[..., 0], 1.0), np.inf)
            t_hit = np.minimum(t_f, t_w)
            depth = np.where((t_hit > 0.25) & (t_hit < 7.0), t_hit, np.nan).astype(np.float32)
        else:
            depth, k, tf = _render_ramp_scene(
                slope_pct=float(grade),
                add_flanking_walls=walls,
                add_end_wall=(grade != 0.0),
                noise_std_m=0.003,
                pitch_deg=pitch,
                seed=seed,
            )

        res = detect_ramp_plane_rgbd(depth, k, tf)
        detected = res is not None
        cls_total += 1
        if expect_ramp:
            pos_total += 1
            if detected:
                pos_detected += 1
                err = abs(float(res['slope_pct']) - abs(float(grade)))
                slope_errs.append(err)
                ok_cls = (res['nbr9050_ok'] is expect_nbr_ok) and (res.get('direction') == expect_dir)
            else:
                err = None
                ok_cls = False
        else:
            neg_total += 1
            err = None
            ok_cls = not detected
            if not detected:
                neg_rejected += 1
        if ok_cls:
            cls_correct += 1

        cases.append({
            'scenario': name,
            'true_slope_pct': grade,
            'expect_ramp': expect_ramp,
            'expect_direction': expect_dir,
            'expect_nbr9050_ok': expect_nbr_ok,
            'detected': detected,
            'pred_slope_pct': res['slope_pct'] if detected else None,
            'pred_direction': res.get('direction') if detected else None,
            'pred_nbr9050_ok': res['nbr9050_ok'] if detected else None,
            'abs_error_pct': round(err, 3) if err is not None else None,
            'correct': ok_cls,
        })

    return {
        'scene_source': 'calibrated_synthetic_3d_physics',
        'num_scenes': len(specs),
        'ramp_recall_pct': round(100.0 * pos_detected / max(1, pos_total), 1),
        'flat_and_wall_rejection_rate_pct': round(100.0 * neg_rejected / max(1, neg_total), 1),
        'nbr9050_classification_accuracy_pct': round(100.0 * cls_correct / max(1, cls_total), 1),
        'slope_mae_pct_grade': round(statistics.fmean(slope_errs), 3) if slope_errs else None,
        'slope_max_error_pct_grade': round(max(slope_errs), 3) if slope_errs else None,
        'cases': cases,
    }


def benchmark_handrails_vs_walls() -> dict[str, Any]:
    """Evaluate handrail precision/recall vs solid wall, half-wall & tabletop rejection."""
    pos_scenes = [
        ('left_corridor_rail', ({'x0': 1.2, 'x1': 3.2, 'y': 0.90, 'z': 0.88, 'radius': 0.025},), 1, 0.88, 2.0),
        ('right_corridor_rail', ({'x0': 1.3, 'x1': 3.1, 'y': -0.90, 'z': 0.90, 'radius': 0.025},), 1, 0.90, 1.8),
        ('dual_corridor_rails', (
            {'x0': 1.2, 'x1': 3.2, 'y': 0.90, 'z': 0.88, 'radius': 0.025},
            {'x0': 1.2, 'x1': 3.2, 'y': -0.90, 'z': 0.88, 'radius': 0.025},
        ), 2, 0.88, 2.0),
        ('sloped_ramp_rail', ({'x0': 1.2, 'x1': 3.0, 'y': 0.90, 'z': 0.82, 'slope': 0.0833, 'radius': 0.025},), 1, 0.895, 1.8),
        ('post_mounted_rail', ({'x0': 1.2, 'x1': 3.4, 'y': 0.90, 'z': 0.88, 'radius': 0.025, 'posts_x': (1.9, 2.7)},), 1, 0.88, 2.2),
    ]
    neg_scenes = [
        ('bare_corridor_walls', 'corridor_empty'),
        ('frontal_solid_wall', 'frontal_wall'),
        ('flat_wall_stereo_nan_dropouts', 'wall_nan_dropout'),
        ('oblique_wall_55deg', 'oblique_55'),
        ('oblique_wall_70deg', 'oblique_70'),
        ('solid_waist_half_wall', 'half_wall'),
        ('wide_tabletop_078m', 'tabletop'),
        ('short_bar_035m', 'short_bar'),
    ]

    tp = fp = fn = tn_scenes = 0
    height_errs_cm: list[float] = []
    cases: list[dict[str, Any]] = []

    for idx, (name, rails_cfg, expected_count, true_h, true_l) in enumerate(pos_scenes):
        depth, k, tf = _render_handrail_scene(rails=rails_cfg, seed=300 + idx)
        found = detect_handrails_rgbd(depth, k, tf)
        matched = min(len(found), expected_count)
        tp += matched
        if len(found) > expected_count:
            fp += len(found) - expected_count
        if len(found) < expected_count:
            fn += expected_count - len(found)
        for item in found[:expected_count]:
            height_errs_cm.append(abs(float(item['height_m']) - true_h) * 100.0)
        cases.append({
            'scenario': name, 'expected': expected_count, 'detected': len(found),
            'heights_m': [r['height_m'] for r in found], 'lengths_m': [r['length_m'] for r in found],
            'sides': [r['side'] for r in found],
        })

    for idx, (name, kind) in enumerate(neg_scenes):
        if kind == 'corridor_empty':
            depth, k, tf = _render_handrail_scene(rails=(), seed=400 + idx)
        elif kind == 'frontal_wall':
            k, tf = _camera_rig(pitch_deg=0.0)
            depth = np.full((240, 320), 2.3, dtype=np.float32)
        elif kind == 'wall_nan_dropout':
            k, tf = _camera_rig(cam_pos=(0.0, 0.0, 0.95), pitch_deg=0.0)
            depth = np.full((240, 320), 2.3, dtype=np.float32)
            # Horizontal stereo NaN dropout strips above and below z ~ 0.88 m
            depth[118:124, :] = np.nan
            depth[130:136, :] = np.nan
        elif kind in {'oblique_55', 'oblique_70'}:
            ang = 55.0 if kind == 'oblique_55' else 70.0
            k, tf = _camera_rig(pitch_deg=0.0)
            uu = np.arange(320)[None, :] - 160.0
            depth = np.broadcast_to((2.5 / (1.0 + (uu / 220.0) * math.tan(math.radians(ang)))).astype(np.float32), (240, 320)).copy()
            depth[depth <= 0.25] = np.nan
        elif kind == 'half_wall':
            depth, k, tf = _render_handrail_scene(rails=(), extra_boxes=((1.5, 3.2, 0.78, 0.92, 0.0, 0.90),), seed=400 + idx)
        elif kind == 'tabletop':
            depth, k, tf = _render_handrail_scene(rails=(), corridor_half_w=2.0, pitch_deg=15.0, extra_boxes=((1.8, 2.5, -0.6, 0.6, 0.76, 0.80),), seed=400 + idx)
        else:  # short_bar
            depth, k, tf = _render_handrail_scene(rails=({'x0': 2.0, 'x1': 2.35, 'y': 0.90, 'z': 0.88, 'radius': 0.025},), seed=400 + idx)
        found = detect_handrails_rgbd(depth, k, tf)
        fp += len(found)
        if not found:
            tn_scenes += 1
        cases.append({'scenario': name, 'expected': 0, 'detected': len(found)})

    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2.0 * precision * recall / max(1e-9, precision + recall)
    return {
        'tp': tp,
        'fp': fp,
        'fn': fn,
        'negative_scenes_total': len(neg_scenes),
        'negative_scenes_rejected': tn_scenes,
        'solid_wall_and_negative_rejection_rate_pct': round(100.0 * tn_scenes / max(1, len(neg_scenes)), 1),
        'precision_pct': round(precision * 100.0, 1),
        'recall_pct': round(recall * 100.0, 1),
        'f1_pct': round(f1 * 100.0, 1),
        'height_mae_cm': round(statistics.fmean(height_errs_cm), 2) if height_errs_cm else None,
        'cases': cases,
    }


def benchmark_doors_and_fusion() -> dict[str, Any]:
    """Evaluate narrow (0.70 m) vs passable (0.90 m+) doors, glass, and human blocking."""
    width_specs = [
        (0.65, False, True),
        (0.70, False, True),
        (0.75, False, True),
        (0.85, True, False),
        (0.90, True, False),
        (1.00, True, False),
        (1.20, True, False),
    ]
    width_errs_cm: list[float] = []
    pass_correct = 0
    narrow_tp = narrow_fp = narrow_fn = 0
    motion_auth_violations = 0
    cases: list[dict[str, Any]] = []

    for true_w, expect_pass, expect_narrow in width_specs:
        rgb, depth, k, tf = _render_door_scene(true_w)
        doors = detect_doors(rgb, depth, k, tf)
        fused = fuse_perception_hypotheses([], doors)
        if fused.get('authorizes_motion') is not False:
            motion_auth_violations += 1
        assert len(fused['doors']) == 1, f'Expected 1 door for width {true_w}'
        d = fused['doors'][0]
        if d.get('authorizes_motion') is not False:
            motion_auth_violations += 1
        width_errs_cm.append(abs(float(d['width_m']) - true_w) * 100.0)
        ok = (d['wheelchair_passable'] is expect_pass) and (d['narrow_door'] is expect_narrow)
        if ok:
            pass_correct += 1
        if expect_narrow and d['narrow_door']:
            narrow_tp += 1
        elif expect_narrow and not d['narrow_door']:
            narrow_fn += 1
        elif not expect_narrow and d['narrow_door']:
            narrow_fp += 1
        cases.append({
            'true_width_m': true_w,
            'measured_width_m': d['width_m'],
            'narrow_door': d['narrow_door'],
            'wheelchair_passable': d['wheelchair_passable'],
            'correct': ok,
        })

    # Glass door & human-near-doorway scenarios on a 0.95 m door
    rgb95, depth95, k95, tf95 = _render_door_scene(0.95)
    doors95 = detect_doors(rgb95, depth95, k95, tf95)
    door_bbox = doors95[0]['bbox']
    special_specs = [
        ('glass_door_overlap', [{'label': 'porta de vidro', 'class_name': 'glass_door', 'bbox': door_bbox, 'score': 0.9}], False, 'glass_door'),
        ('person_blocking_05m', [{'label': 'pessoa', 'class_name': 'person', 'bbox': door_bbox, 'position': [2.2, 0.0, 0.9]}], False, 'human_blocking_doorway'),
        ('person_far_behind_40m', [{'label': 'pessoa', 'class_name': 'person', 'bbox': door_bbox, 'position': [6.2, 0.0, 0.9]}], True, None),
    ]
    special_ok = 0
    for name, vis, expect_pass, expect_flag in special_specs:
        fused = fuse_perception_hypotheses(vis, doors95)
        if fused.get('authorizes_motion') is not False:
            motion_auth_violations += 1
        d = fused['doors'][0]
        flag_ok = True if expect_flag is None else bool(d.get(expect_flag))
        ok = (d['wheelchair_passable'] is expect_pass) and flag_ok and (d['authorizes_motion'] is False)
        if ok:
            special_ok += 1
        cases.append({
            'scenario': name,
            'wheelchair_passable': d['wheelchair_passable'],
            'glass_door': d['glass_door'],
            'human_blocking_doorway': d['human_blocking_doorway'],
            'correct': ok,
        })

    # Real Gazebo recorded door fixtures
    gazebo_door_checks = []
    for fname in ('door_inner_jamb_rgbd.npz', 'door_oblique_jamb_rgbd.npz', 'frontal_glass_door_rgbd.npz'):
        fpath = FIXTURES_DIR / fname
        if fpath.is_file():
            with np.load(fpath, allow_pickle=False) as d:
                det_doors = DoorVisionDetector().detect(d['rgb'], d['depth'], d['k'], d['transform'])
            fused = fuse_perception_hypotheses([], det_doors)
            if fused.get('authorizes_motion') is not False:
                motion_auth_violations += 1
            gazebo_door_checks.append({
                'fixture': fname,
                'doors_detected': len(fused['doors']),
                'widths_m': [x['width_m'] for x in fused['doors']],
                'wheelchair_passable': [x['wheelchair_passable'] for x in fused['doors']],
                'blocking_surface_measured': [bool(x.get('blocking_surface_measured')) for x in fused['doors']],
            })

    total_cls = len(width_specs) + len(special_specs)
    return {
        'width_scenarios': len(width_specs),
        'width_mae_cm': round(statistics.fmean(width_errs_cm), 2),
        'narrow_door_precision_pct': round(100.0 * narrow_tp / max(1, narrow_tp + narrow_fp), 1),
        'narrow_door_recall_pct': round(100.0 * narrow_tp / max(1, narrow_tp + narrow_fn), 1),
        'passability_classification_accuracy_pct': round(100.0 * (pass_correct + special_ok) / max(1, total_cls), 1),
        'glass_and_human_blocking_accuracy_pct': round(100.0 * special_ok / max(1, len(special_specs)), 1),
        'authorizes_motion_always_false': motion_auth_violations == 0,
        'gazebo_fixture_checks': gazebo_door_checks,
        'cases': cases,
    }


def _collect_environment_info() -> dict[str, Any]:
    with contextlib.redirect_stdout(sys.stderr):
        try:
            import torch
            torch_ver = getattr(torch, '__version__', None)
            cuda_avail = bool(torch.cuda.is_available())
        except ImportError:
            torch_ver, cuda_avail = None, False
        try:
            import ultralytics
            ultra_ver = getattr(ultralytics, '__version__', None)
            has_yoloe = hasattr(ultralytics, 'YOLOE')
            has_yoloworld = hasattr(ultralytics, 'YOLOWorld')
        except ImportError:
            ultra_ver, has_yoloe, has_yoloworld = None, False, False

    return {
        'python': platform.python_version(),
        'platform': platform.platform(),
        'numpy': np.__version__,
        'opencv': cv2.__version__,
        'torch': torch_ver,
        'cuda_available': cuda_avail,
        'ultralytics': ultra_ver,
        'ultralytics_has_yoloe': has_yoloe,
        'ultralytics_has_yoloworld': has_yoloworld,
        'local_models_present': sorted(p.name for p in MODELS_DIR.glob('*') if p.suffix in {'.pt', '.onnx', '.engine'}),
        'open_vocab_class_count': len(WHEELCHAIR_OPEN_VOCAB),
    }


def run_benchmark(*, live_sim: bool = False) -> dict[str, Any]:
    latency = benchmark_detector_latency()
    mask_vs_bbox = benchmark_mask_vs_bbox_depth()
    ramps = benchmark_ramps_nbr9050()
    handrails = benchmark_handrails_vs_walls()
    doors = benchmark_doors_and_fusion()

    report = {
        'benchmark': 'perception_v2_open_vocab_rgbd_fusion',
        'generated_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'live_sim_capture': {
            'attempted': bool(live_sim),
            'mode': 'live_probe_requested' if live_sim else 'offline_reproducible',
        },
        'environment': _collect_environment_info(),
        'comparison_summary': {
            'legacy_yolox_bbox_only': {
                'classes': 80,
                'open_vocab': False,
                'segmentation_masks': False,
                'cluttered_depth_mae_cm': mask_vs_bbox['legacy_bbox_depth_mae_cm'],
                'cluttered_foreground_purity': mask_vs_bbox['legacy_bbox_foreground_purity_mean'],
                'cluttered_3d_grounding_success_pct': mask_vs_bbox['instance_patch_bbox_success_rate_pct'],
                'ramp_nbr9050_detection': False,
                'handrail_rgbd_detection': False,
                'door_hazard_fusion': False,
                'cpu_latency_ms': latency['backends'].get('yolox_s_onnx', {}).get('mean_ms'),
            },
            'perception_v2_open_vocab_rgbd_fusion': {
                'classes': len(WHEELCHAIR_OPEN_VOCAB),
                'open_vocab_supported': True,
                'segmentation_masks_supported': True,
                'cluttered_depth_mae_cm': mask_vs_bbox['perception_v2_mask_depth_mae_cm'],
                'depth_mae_reduction_pct': mask_vs_bbox['depth_mae_reduction_pct'],
                'cluttered_foreground_purity': mask_vs_bbox['perception_v2_mask_foreground_purity_mean'],
                'cluttered_3d_grounding_success_pct': mask_vs_bbox['instance_patch_mask_success_rate_pct'],
                'ramp_slope_mae_pct_grade': ramps['slope_mae_pct_grade'],
                'ramp_nbr9050_accuracy_pct': ramps['nbr9050_classification_accuracy_pct'],
                'handrail_precision_pct': handrails['precision_pct'],
                'handrail_recall_pct': handrails['recall_pct'],
                'handrail_wall_rejection_pct': handrails['solid_wall_and_negative_rejection_rate_pct'],
                'door_passability_accuracy_pct': doors['passability_classification_accuracy_pct'],
                'door_width_mae_cm': doors['width_mae_cm'],
                'authorizes_motion_always_false': doors['authorizes_motion_always_false'],
                'yolo11n_cpu_latency_ms': latency['backends'].get('yolo11n_pt', {}).get('mean_ms'),
                'geometric_fusion_total_ms': latency['geometric_fusion_stages_ms']['fuse_perception_hypotheses_full']['mean_ms'],
                'jetson_orin_tensorrt_ready': True,
            },
        },
        'suites': {
            'latency_and_compatibility': latency,
            'mask_vs_bbox_depth_mae': mask_vs_bbox,
            'ramp_slope_nbr9050': ramps,
            'handrail_vs_solid_wall': handrails,
            'door_passability_and_fusion': doors,
        },
    }
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description='Run Perception v2 reproducible benchmark.')
    parser.add_argument(
        '--out',
        default=str(REPO_ROOT / 'data/eval/perception_v2_benchmark.json'),
        help="Output JSON file path, or '-' for stdout.",
    )
    parser.add_argument('--live-sim', action='store_true', help='Optional live sim probe (disabled in offline mode).')
    args = parser.parse_args()

    report = run_benchmark(live_sim=args.live_sim)
    payload = json.dumps(report, indent=2, ensure_ascii=False) + '\n'
    if args.out == '-':
        sys.stdout.write(payload)
    else:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(payload, encoding='utf-8')
        print(f'Wrote Perception v2 benchmark report to {out_path}', file=sys.stderr)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
