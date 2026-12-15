"""Integration tests for real-life map doors, launcher snapshot selection, and multi-joint access."""
from __future__ import annotations

import json
import math
import os
import runpy
import stat
import subprocess
import sys
import tempfile
import threading
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
from http.cookies import SimpleCookie

import numpy as np
from fastapi import FastAPI, Response
from fastapi.testclient import TestClient
from pydantic import ValidationError
from sensor_msgs.msg import JointState

NARA_SIM_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = NARA_SIM_ROOT.parent
SCRIPTS_DIR = NARA_SIM_ROOT / 'src/smartwheelchair/scripts'
for _p in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import backend.auth as auth
import backend.doors as doors
from backend.agent.context import confirm_real_sensor_opening, measure_rgbd_aperture
from core.door_access import DoorAccess, DoorDevice, hash_password
from nara_aperture import (
    MIN_APERTURE_DETECTION_WIDTH_M,
    MIN_WHEELCHAIR_CROSSING_WIDTH_M,
    inspect_aperture,
)
from nara_door_vision import DoorVisionDetector, depth_jamb_proposals, detect_doors
from nara_place_geometry import (
    MIN_VISUAL_DOOR_WIDTH_M,
    MIN_WHEELCHAIR_DOOR_WIDTH_M,
    visual_door_geometry,
)
from nara_rgbd_mapping import MappingService


def _render_door_packet(
    door_width_m: float,
    *,
    closed_depth_m: float | None = None,
    white_on_white: bool = False,
):
    """Synthesize a calibrated frontal RGB-D capture of a doorway of exact clear width."""
    h, w = 240, 320
    fx = fy = 220.0
    cx, cy = 160.0, 120.0
    k = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=float)
    tf = np.array(
        [
            [0.0, 0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0, 0.0],
            [0.0, -1.0, 0.0, 1.2],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=float,
    )
    vv, uu = np.mgrid[:h, :w]
    rays_opt = np.stack([(uu - cx) / fx, (vv - cy) / fy, np.ones_like(uu, dtype=float)], axis=-1)
    rays_map = rays_opt @ tf[:3, :3].T
    origin = tf[:3, 3]
    denom_x = np.where(np.abs(rays_map[..., 0]) > 1e-6, rays_map[..., 0], 1e-6)
    t_wall = (2.0 - origin[0]) / denom_x
    p_wall = origin + t_wall[..., None] * rays_map
    in_open = (
        (t_wall > 0.0)
        & (np.abs(p_wall[..., 1]) < door_width_m * 0.5)
        & (p_wall[..., 2] >= 0.0)
        & (p_wall[..., 2] <= 2.10)
    )
    in_frame = (
        (t_wall > 0.0)
        & (~in_open)
        & (np.abs(p_wall[..., 1]) <= door_width_m * 0.5 + 0.14)
        & (p_wall[..., 2] >= 0.0)
        & (p_wall[..., 2] <= 2.25)
    )
    t_back = (5.0 - origin[0]) / denom_x
    t_hit = np.where(in_open, t_back, t_wall)
    if closed_depth_m is not None:
        t_leaf = (closed_depth_m - origin[0]) / denom_x
        t_hit = np.where(in_open & (t_leaf > 0.0), t_leaf, t_hit)
    depth = np.where(t_hit > 0.25, t_hit, np.nan).astype(np.float32)
    if white_on_white:
        rgb = np.full((h, w, 3), 235, dtype=np.uint8)
    else:
        rgb = np.full((h, w, 3), 185, dtype=np.uint8)
        rgb[in_frame] = [48, 52, 58]
        rgb[in_open] = [135, 142, 148]
    return rgb, depth, k, tf


class NarrowDoorDetectionVsCrossingPolicyTests(unittest.TestCase):
    """Critical #1: detect 0.70 m everyday doors without weakening >=0.80 m crossing policy."""

    def test_constants_separate_visual_detection_from_wheelchair_crossing(self):
        self.assertAlmostEqual(MIN_VISUAL_DOOR_WIDTH_M, 0.55)
        self.assertAlmostEqual(MIN_APERTURE_DETECTION_WIDTH_M, 0.55)
        self.assertGreaterEqual(MIN_WHEELCHAIR_DOOR_WIDTH_M, 0.80)
        self.assertGreaterEqual(MIN_WHEELCHAIR_CROSSING_WIDTH_M, 0.80)

    def test_070m_restroom_door_detected_by_edges_and_depth_while_sub_055m_rejected(self):
        # Sub-0.55 m openings are rejected across both RGB-edges and white-on-white depth paths.
        for too_narrow in (0.42, 0.50):
            for white in (False, True):
                rgb, depth, k, tf = _render_door_packet(too_narrow, white_on_white=white)
                self.assertEqual(detect_doors(rgb, depth, k, tf), [])

        # 0.70 m everyday restroom door is detected and flagged as narrow for wheelchair.
        for white in (False, True):
            with self.subTest(white_on_white=white):
                rgb, depth, k, tf = _render_door_packet(0.70, white_on_white=white)
                if white:
                    self.assertTrue(depth_jamb_proposals(depth, k=k, transform=tf))
                detected = detect_doors(rgb, depth, k, tf)
                self.assertEqual(len(detected), 1)
                door = detected[0]
                self.assertAlmostEqual(door['width_m'], 0.70, delta=0.04)
                self.assertTrue(door['narrow_for_wheelchair'])
                self.assertFalse(door['wheelchair_passable_width'])
                self.assertFalse(door['target_width_80_100_cm'])
                self.assertFalse(door.get('traversable', False))

        # Closed/recessed 0.70 m door is detected by DoorVisionDetector with blocking_surface_measured.
        with patch.dict('os.environ', {'NARA_DOOR_PROFILE': 'edges', 'NARA_DOOR_YOLO_WEIGHTS': ''}):
            detector = DoorVisionDetector()
            rgb_c, depth_c, k_c, tf_c = _render_door_packet(0.70, closed_depth_m=2.35)
            closed_doors = detector.detect(rgb_c, depth_c, k_c, tf_c)
        self.assertEqual(len(closed_doors), 1)
        self.assertAlmostEqual(closed_doors[0]['width_m'], 0.70, delta=0.04)
        self.assertTrue(closed_doors[0]['narrow_for_wheelchair'])
        self.assertTrue(closed_doors[0].get('blocking_surface_measured'))

    def test_070m_open_aperture_is_measured_optically_but_blocked_by_all_crossing_gates(self):
        rgb, depth, k, tf = _render_door_packet(0.70)
        detected = detect_doors(rgb, depth, k, tf)
        self.assertEqual(len(detected), 1)
        portal = {
            **detected[0],
            'id': 'portal-restroom',
            'frame_id': 'map',
            'tracking_status': 'confirmed',
        }

        # Optical slab inspection measures the 0.70 m opening (~0.65 m interior clear
        # between the two outermost jamb-edge columns at 2.5 cm spacing) while marking it narrow.
        aperture = inspect_aperture(portal, depth, k, tf)
        self.assertIsNotNone(aperture)
        self.assertAlmostEqual(aperture['width_m'], 0.65, delta=0.04)
        self.assertLess(aperture['width_m'], 0.75)
        self.assertEqual(aperture['aperture_status'], 'open_rgbd_clear')
        self.assertTrue(aperture['narrow_for_wheelchair'])
        self.assertFalse(aperture['wheelchair_passable_width'])
        self.assertIsNone(inspect_aperture({**portal, 'width_m': 0.50}, depth, k, tf))

        # Wheelchair crossing gates strictly reject 0.70 m openings.
        packet = (rgb, depth, k, tf, 1.0, 10.0)
        rgbd_gate = measure_rgbd_aperture(portal, packet)
        self.assertIsNotNone(rgbd_gate)
        self.assertFalse(rgbd_gate['clear'])
        self.assertEqual(rgbd_gate['reason'], 'rgbd_aperture_narrow_or_unknown')

        frontal_eval = MappingService._evaluate_frontal_rgbd_aperture(portal, packet)
        self.assertFalse(frontal_eval['rgbd_aperture_clear'])
        self.assertAlmostEqual(frontal_eval['clear_width_m'], aperture['width_m'], places=3)

        snapshot = {
            'frame_id': 'map',
            'persistence': {'map_id': 'map-1', 'localization': 'slam_live'},
            'semantic_memory': {'last_visit_pose': [0.0, 0.0, 0.0], 'portals': [portal]},
            'closed_doors': [],
        }
        verdict = confirm_real_sensor_opening(SimpleNamespace(generation=1), snapshot, portal, packet=packet, now=10.0)
        self.assertFalse(verdict['confirmed'])
        self.assertEqual(verdict['reason'], 'portal_too_narrow')

        # Standard >= 0.80 m doors retain wheelchair_passable_width=True.
        rgb_w, depth_w, k_w, tf_w = _render_door_packet(0.90)
        wide_door = detect_doors(rgb_w, depth_w, k_w, tf_w)[0]
        self.assertFalse(wide_door['narrow_for_wheelchair'])
        self.assertTrue(wide_door['wheelchair_passable_width'])
        self.assertTrue(wide_door['target_width_80_100_cm'])
        self.assertIsNotNone(visual_door_geometry({'bbox': [0.35, 0.15, 0.65, 0.85]}, depth_w, k_w, tf_w))

    def test_adjacent_070m_doors_separated_by_045m_pier_never_merge_into_fake_wide_door(self):
        h, w = 240, 320
        fx = fy = 220.0
        cx, cy = 160.0, 120.0
        k = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=float)
        tf = np.array(
            [
                [0.0, 0.0, 1.0, 0.0],
                [-1.0, 0.0, 0.0, 0.0],
                [0.0, -1.0, 0.0, 1.2],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=float,
        )
        vv, uu = np.mgrid[:h, :w]
        rays_opt = np.stack([(uu - cx) / fx, (vv - cy) / fy, np.ones_like(uu, dtype=float)], axis=-1)
        rays_map = rays_opt @ tf[:3, :3].T
        origin = tf[:3, 3]
        denom_x = np.where(np.abs(rays_map[..., 0]) > 1e-6, rays_map[..., 0], 1e-6)
        t_wall = (2.2 - origin[0]) / denom_x
        p_wall = origin + t_wall[..., None] * rays_map
        py, pz = p_wall[..., 1], p_wall[..., 2]
        door_1 = (t_wall > 0.0) & (py > -0.925) & (py < -0.225) & (pz >= 0.0) & (pz <= 2.10)
        door_2 = (t_wall > 0.0) & (py > 0.225) & (py < 0.925) & (pz >= 0.0) & (pz <= 2.10)
        frame_1 = (
            (t_wall > 0.0)
            & (~door_1)
            & (py >= -1.045)
            & (py <= -0.105)
            & (pz >= 0.0)
            & (pz <= 2.24)
        )
        frame_2 = (
            (t_wall > 0.0)
            & (~door_2)
            & (py >= 0.105)
            & (py <= 1.045)
            & (pz >= 0.0)
            & (pz <= 2.24)
        )
        t_back = (5.2 - origin[0]) / denom_x
        depth = np.where(door_1 | door_2, t_back, t_wall).astype(np.float32)
        depth[depth <= 0.25] = np.nan

        for white in (False, True):
            if white:
                rgb = np.full((h, w, 3), 235, dtype=np.uint8)
            else:
                rgb = np.full((h, w, 3), 185, dtype=np.uint8)
                rgb[frame_1 | frame_2] = [48, 52, 58]
                rgb[door_1 | door_2] = [135, 142, 148]
            with self.subTest(white_on_white=white):
                detected = detect_doors(rgb, depth, k, tf)
                self.assertEqual(len(detected), 2, detected)
                ys = sorted(d['y'] for d in detected)
                self.assertAlmostEqual(ys[0], -0.575, delta=0.08)
                self.assertAlmostEqual(ys[1], 0.575, delta=0.08)
                for d in detected:
                    self.assertAlmostEqual(d['width_m'], 0.70, delta=0.06)
                    self.assertTrue(d['narrow_for_wheelchair'])
                    self.assertFalse(d['wheelchair_passable_width'])

        # Full DoorVisionDetector must also keep both 0.70 m doors without fake pier portals.
        rgb_edges = np.full((h, w, 3), 185, dtype=np.uint8)
        rgb_edges[frame_1 | frame_2] = [48, 52, 58]
        rgb_edges[door_1 | door_2] = [135, 142, 148]
        with patch.dict('os.environ', {'NARA_DOOR_PROFILE': 'edges', 'NARA_DOOR_YOLO_WEIGHTS': ''}):
            det = DoorVisionDetector()
            det_doors = det.detect(rgb_edges, depth, k, tf)
        self.assertEqual(len(det_doors), 2, det_doors)
        self.assertTrue(all(d['narrow_for_wheelchair'] for d in det_doors))
        self.assertTrue(all(not d['wheelchair_passable_width'] for d in det_doors))


class StartResearchStackWorldSelectionTests(unittest.TestCase):
    """Critical #2: start_research_stack.sh launch-aware world defaults & snapshot check."""

    SCRIPT = REPO_ROOT / 'nara-sim/tools/start_research_stack.sh'

    def _run_helper(self, bash_body: str, *, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
        merged_env = os.environ.copy()
        if env:
            merged_env.update(env)
        cmd = f'source "{self.SCRIPT}" && {bash_body}'
        return subprocess.run(['bash', '-c', cmd], capture_output=True, text=True, env=merged_env)

    def test_launch_selects_matching_default_world_and_rejects_unknown_launch(self):
        r_door = self._run_helper(f'nara_select_world_source "{REPO_ROOT}" "door_lab.launch.py" ""')
        self.assertEqual(r_door.returncode, 0, r_door.stderr)
        self.assertEqual(
            Path(r_door.stdout.strip()),
            REPO_ROOT / 'nara-sim/src/smartwheelchair/worlds/nara_door_lab.world',
        )

        r_sim = self._run_helper(f'nara_select_world_source "{REPO_ROOT}" "sim_all.launch.py" ""')
        self.assertEqual(r_sim.returncode, 0, r_sim.stderr)
        self.assertEqual(
            Path(r_sim.stdout.strip()),
            REPO_ROOT / 'nara-sim/src/smartwheelchair/worlds/nara_research.world',
        )

        r_override = self._run_helper(
            f'nara_select_world_source "{REPO_ROOT}" "sim_all.launch.py" "/workspace/nara-sim/src/smartwheelchair/worlds/nara_door_lab.world"'
        )
        self.assertEqual(r_override.returncode, 0, r_override.stderr)
        self.assertEqual(
            Path(r_override.stdout.strip()),
            REPO_ROOT / 'nara-sim/src/smartwheelchair/worlds/nara_door_lab.world',
        )

        r_bad = self._run_helper(f'nara_select_world_source "{REPO_ROOT}" "bad.launch.py" ""')
        self.assertNotEqual(r_bad.returncode, 0)

    def test_stale_snapshot_replaced_when_sim_stopped_and_preserved_when_sim_running(self):
        research_world = REPO_ROOT / 'nara-sim/src/smartwheelchair/worlds/nara_research.world'
        door_lab_world = REPO_ROOT / 'nara-sim/src/smartwheelchair/worlds/nara_door_lab.world'
        with tempfile.TemporaryDirectory() as tmp:
            snapshot = Path(tmp) / 'runtime-world.sdf'
            # Seed a read-only (0444) stale nara_research snapshot.
            r_init = self._run_helper(f'nara_prepare_world_snapshot "{snapshot}" "{research_world}" "false"')
            self.assertEqual(r_init.returncode, 0, r_init.stderr)
            self.assertEqual(stat.S_IMODE(snapshot.stat().st_mode), 0o444)
            self.assertEqual(ET.parse(snapshot).getroot().find('world').get('name'), 'nara_research')

            # While nara_research_sim IS running, switching to door_lab MUST fail closed without mutating snapshot.
            before_bytes = snapshot.read_bytes()
            r_running = self._run_helper(f'nara_prepare_world_snapshot "{snapshot}" "{door_lab_world}" "true"')
            self.assertNotEqual(r_running.returncode, 0)
            self.assertEqual(snapshot.read_bytes(), before_bytes)

            # When nara_research_sim is NOT running, stale nara_research snapshot is cleanly replaced with nara_door_lab!
            r_fresh = self._run_helper(
                f'nara_prepare_world_snapshot "{snapshot}" "{door_lab_world}" "false" && printf "REPLACED=%s" "$NARA_SNAPSHOT_REPLACED"'
            )
            self.assertEqual(r_fresh.returncode, 0, r_fresh.stderr)
            self.assertIn('REPLACED=1', r_fresh.stdout)
            self.assertEqual(ET.parse(snapshot).getroot().find('world').get('name'), 'nara_door_lab')
            self.assertEqual(stat.S_IMODE(snapshot.stat().st_mode), 0o444)

    def test_end_to_end_script_execution_with_stubbed_docker_replaces_stale_world_and_container(self):
        research_world = REPO_ROOT / 'nara-sim/src/smartwheelchair/worlds/nara_research.world'
        door_lab_world = REPO_ROOT / 'nara-sim/src/smartwheelchair/worlds/nara_door_lab.world'
        with tempfile.TemporaryDirectory() as tmp:
            sandbox = Path(tmp)
            (sandbox / 'nara-sim/tools').mkdir(parents=True)
            (sandbox / 'nara-sim/src/smartwheelchair/worlds').mkdir(parents=True)
            (sandbox / 'nara-sim/evidence/maps').mkdir(parents=True)
            (sandbox / 'bin').mkdir()
            (sandbox / 'nara-sim/tools/start_research_stack.sh').write_text(self.SCRIPT.read_text(), encoding='utf-8')
            (sandbox / 'nara-sim/tools/map_storage.sh').write_text(
                (REPO_ROOT / 'nara-sim/tools/map_storage.sh').read_text(), encoding='utf-8'
            )
            (sandbox / 'nara-sim/src/smartwheelchair/worlds/nara_research.world').write_bytes(
                research_world.read_bytes()
            )
            (sandbox / 'nara-sim/src/smartwheelchair/worlds/nara_door_lab.world').write_bytes(
                door_lab_world.read_bytes()
            )
            stale_snap = sandbox / 'nara-sim/evidence/maps/runtime-world.sdf'
            stale_snap.write_bytes(research_world.read_bytes())
            stale_snap.chmod(0o444)

            log_file = sandbox / 'docker_calls.log'
            (sandbox / 'run_unified.sh').write_text('#!/usr/bin/env bash\nexit 0\n', encoding='utf-8')
            # Export shell functions rather than executable scripts in /tmp so the test
            # works even when /tmp is mounted with `noexec` in hardened Docker CI.
            sim_removed = sandbox / 'sim_removed'
            nav_removed = sandbox / 'nav_removed'
            nav_running = sandbox / 'nav_running'
            nav_running.touch()
            wrapper = f"""
git() {{ echo AULO-LLM; }}
docker() {{
    echo "$*" >> "{log_file}"
    if [[ "$1" == "image" && "$2" == "inspect" ]]; then return 0; fi
    if [[ "$1" == "container" && "$2" == "inspect" && "$3" == "nara_research_sim" ]]; then
        [[ ! -f "{sim_removed}" ]] && return 0 || return 1
    fi
    if [[ "$1" == "container" && "$2" == "inspect" && "$3" == "nara_navigation_stack" ]]; then
        [[ ! -f "{nav_removed}" ]] && return 0 || return 1
    fi
    if [[ "$1" == "container" && "$2" == "inspect" ]]; then return 1; fi
    if [[ "$1" == "rm" && "$2" == "nara_research_sim" ]]; then touch "{sim_removed}"; return 0; fi
    if [[ "$1" == "rm" && "$2" == "nara_navigation_stack" ]]; then touch "{nav_removed}"; return 0; fi
    if [[ "$1" == "inspect" && "$2" == "nara_research_sim" ]]; then
        if [[ "$*" == *"State.Running"* ]]; then echo "false"; return 0; fi
        if [[ "$*" == *"Config.Cmd"* ]]; then echo "ros2 launch smartwheelchair sim_all.launch.py robot_codename:=alfa"; return 0; fi
    fi
    if [[ "$1" == "inspect" && "$2" == "nara_navigation_stack" ]]; then
        if [[ "$*" == *"State.Running"* ]]; then
            [[ -f "{nav_running}" ]] && echo "true" || echo "false"
            return 0
        fi
        return 0
    fi
    return 0
}}
export -f git docker
bash "{sandbox / 'nara-sim/tools/start_research_stack.sh'}"
"""
            env = os.environ.copy()
            env['NARA_SIM_LAUNCH'] = 'door_lab.launch.py'
            env.pop('NARA_WORLD_FILE', None)
            env.pop('NARA_MAPS_HOST', None)

            # 1) When nara_navigation_stack IS still running from the old world, fail closed!
            before_bytes = stale_snap.read_bytes()
            blocked_proc = subprocess.run(['bash', '-c', wrapper], capture_output=True, text=True, env=env)
            self.assertNotEqual(blocked_proc.returncode, 0)
            self.assertEqual(stale_snap.read_bytes(), before_bytes)
            self.assertFalse(sim_removed.exists())
            self.assertFalse(nav_removed.exists())

            # 2) Once both containers are stopped, replace snapshot AND remove BOTH stopped containers!
            nav_running.unlink()
            log_file.write_text('', encoding='utf-8')
            proc = subprocess.run(
                ['bash', '-c', wrapper],
                capture_output=True,
                text=True,
                env=env,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(ET.parse(stale_snap).getroot().find('world').get('name'), 'nara_door_lab')
            calls = log_file.read_text(encoding='utf-8')
            self.assertIn('rm nara_research_sim', calls)
            self.assertIn('rm nara_navigation_stack', calls)
            self.assertIn('ros2 launch smartwheelchair door_lab.launch.py', calls)


class MultiJointAndOptionalPasswordDoorAccessTests(unittest.TestCase):
    """Critical #3: corridor_elevator 2-joint verification, jammed leaf detection, requires_password=False."""

    def test_door_device_schema_backwards_compatibility_and_password_contract(self):
        pw_hash = hash_password('valid-pin-1234')
        single = DoorDevice(
            id='laboratory_access',
            name='Acesso laboratório',
            target_topic='/nara_door_lab/laboratory_access/target',
            feedback_topic='/world/nara_door_lab/model/laboratory_access/joint_state',
            joint_name='opening',
            open_position=1.75,
            password_hash=pw_hash,
        )
        self.assertEqual(single.joint_names, ('opening',))
        self.assertTrue(single.requires_password)

        # requires_password=True strictly rejects None, empty, and non-scrypt hashes.
        for bad_hash in (None, '', '1234', 'plaintext-secret', 'scrypt$short$bad'):
            with self.assertRaises(ValidationError):
                DoorDevice.model_validate(
                    {
                        'id': 'laboratory_access',
                        'name': 'Lab',
                        'target_topic': '/lab/target',
                        'feedback_topic': '/lab/state',
                        'joint_name': 'opening',
                        'open_position': 1.75,
                        'requires_password': True,
                        'password_hash': bad_hash,
                    }
                )

        # Multi-joint elevator with requires_password=False and password_hash=None round-trips via JSON.
        elevator = DoorDevice.model_validate(
            {
                'id': 'corridor_elevator',
                'name': 'Elevador do corredor',
                'target_topic': '/nara_door_lab/corridor_elevator/target',
                'feedback_topic': '/world/nara_door_lab/model/corridor_elevator/joint_state',
                'joint_names': ['left_opening', 'right_opening'],
                'open_position': 0.60,
                'requires_password': False,
            }
        )
        self.assertEqual(elevator.joint_names, ('left_opening', 'right_opening'))
        self.assertEqual(elevator.joint_name, 'left_opening')
        self.assertIsNone(elevator.password_hash)
        reloaded = DoorDevice.model_validate(json.loads(json.dumps(elevator.model_dump())))
        self.assertEqual(reloaded.joint_names, ('left_opening', 'right_opening'))

        # Non-None password_hash when requires_password=False is rejected.
        with self.assertRaises(ValidationError):
            DoorDevice(
                id='corridor_elevator',
                name='Elevador',
                target_topic='/elev/target',
                feedback_topic='/elev/state',
                joint_names=('left_opening', 'right_opening'),
                open_position=0.60,
                requires_password=False,
                password_hash=pw_hash,
            )

    def test_corridor_elevator_requires_both_leaves_and_catches_jammed_right_leaf(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / 'devices.json'
            cfg_path.write_text(
                json.dumps(
                    {
                        'devices': [
                            {
                                'id': 'corridor_elevator',
                                'name': 'Elevador bi-partido',
                                'target_topic': '/nara_door_lab/corridor_elevator/target',
                                'feedback_topic': '/world/nara_door_lab/model/corridor_elevator/joint_state',
                                'joint_names': ['left_opening', 'right_opening'],
                                'open_position': 0.60,
                                'closed_position': 0.0,
                                'requires_password': False,
                            }
                        ]
                    }
                ),
                encoding='utf-8',
            )
            portal_snap = {
                'frame_id': 'map',
                'sensor_age_s': 0.05,
                'persistence': {'map_id': 'map-elev', 'localization': 'current_session'},
                'semantic_memory': {
                    'last_visit_pose': (28.0, 0.0, 0.0),
                    'last_visit_stamp': 10.0,
                    'portals': [
                        {
                            'id': 'portal-elev',
                            'frame_id': 'map',
                            'x': 29.9,
                            'y': 0.0,
                            'yaw': 0.0,
                            'width_m': 1.20,
                            'tracking_status': 'confirmed',
                            'observation_stamps': [10.0],
                        }
                    ],
                },
            }
            ros_ns = [10_000_000_000]
            mapping = SimpleNamespace(
                lock=threading.RLock(),
                suspended=False,
                persistence_status={'localization': 'current_session'},
                slam_poses={},
                store=SimpleNamespace(manifest={'map_id': 'map-elev'}),
                generation=1,
                closed_doors=SimpleNamespace(snapshot=lambda _: []),
                memory=SimpleNamespace(lock=threading.RLock(), latest_pose=(28.0, 0.0, 0.0)),
                detection_preview={'received_at': 100.0},
                snapshot=lambda _: portal_snap,
            )
            pub_mock = Mock()
            node = SimpleNamespace(
                mapping=mapping,
                lock=threading.RLock(),
                stop_requested=True,
                motion_epoch=1,
                navigation=SimpleNamespace(active=False, frame='map'),
                current_linear_speed=0.0,
                current_angular_speed=0.0,
                create_publisher=Mock(return_value=pub_mock),
                create_subscription=Mock(),
                create_timer=Mock(),
                get_clock=lambda: SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=ros_ns[0])),
            )
            rt = doors.DoorRuntime(node, cfg_path)

            def push_joint_state(names, positions):
                ros_ns[0] += 20_000_000
                msg = JointState(name=list(names), position=list(positions))
                msg.header.stamp.sec = ros_ns[0] // 1_000_000_000
                msg.header.stamp.nanosec = ros_ns[0] % 1_000_000_000
                rt.feedback(rt.access.devices['corridor_elevator'], msg)

            with (
                patch('backend.doors.runtime', return_value=rt),
                patch('backend.auth.signing_key', return_value=b'x' * 32),
                patch(
                    'backend.agent.context.current_door_observations',
                    return_value=[{'id': 'portal-elev', 'portal_geometry_verified': True}],
                ),
            ):
                app = FastAPI()
                app.include_router(doors.router)
                client = TestClient(app)
                resp = Response()
                auth.issue_session(resp, 'operator', 'admin')
                cookie = SimpleCookie()
                cookie.load(resp.headers['set-cookie'])
                client.cookies.set(auth.COOKIE, cookie[auth.COOKIE].value)

                # Bind portal and verify initial closed 2-joint state.
                self.assertEqual(
                    client.post(
                        '/api/door-access/bind-portal',
                        json={'device_id': 'corridor_elevator', 'portal_id': 'portal-elev'},
                    ).status_code,
                    200,
                )
                push_joint_state(['left_opening', 'right_opening'], [0.0, 0.0])
                self.assertTrue(rt.mechanism_is_closed('corridor_elevator'))
                self.assertFalse(rt.mechanism_is_open('corridor_elevator'))
                ev0 = rt.portal_mechanism_evidence('portal-elev')
                self.assertEqual(ev0['state'], 'mechanism_not_open')
                self.assertTrue(ev0['closed'])

                # Snapshot exposes requires_password=False and password_configured=False without error.
                snap = client.get('/api/door-access').json()
                self.assertEqual(snap['devices'][0]['requires_password'], False)
                self.assertEqual(snap['devices'][0]['password_configured'], False)

                # Setting a password on a passwordless device is rejected.
                with self.assertRaises(ValueError):
                    rt.access.set_password('corridor_elevator', 'unused-pin')

                # Open without password succeeds via HTTP 202.
                open_resp = client.post(
                    '/api/door-access/open',
                    json={'device_id': 'corridor_elevator', 'observation_id': 'portal-elev'},
                )
                self.assertEqual(open_resp.status_code, 202, open_resp.text)
                self.assertAlmostEqual(pub_mock.publish.call_args.args[0].data, 0.60)

                # Partial JointState missing right_opening is ignored fail-closed.
                prev_stamp = rt.access.feedback['corridor_elevator']['source_stamp_ns']
                push_joint_state(['left_opening'], [0.60])
                self.assertEqual(rt.access.feedback['corridor_elevator']['source_stamp_ns'], prev_stamp)

                # JAMMED RIGHT LEAF: left_opening reaches 0.60, right_opening stuck at 0.12!
                push_joint_state(['left_opening', 'right_opening'], [0.60, 0.12])
                rt.access.tick()
                op_jammed = rt.access.snapshot('operator')['operations'][0]
                self.assertEqual(op_jammed['state'], 'opening')
                self.assertFalse(rt.mechanism_is_open('corridor_elevator'))
                self.assertFalse(rt.mechanism_is_closed('corridor_elevator'))
                ev_jammed = rt.portal_mechanism_evidence('portal-elev')
                self.assertEqual(ev_jammed['state'], 'mechanism_not_open')
                self.assertFalse(ev_jammed['closed'])

                # Once BOTH leaves reach open tolerance, mechanism_open is confirmed.
                push_joint_state(['left_opening', 'right_opening'], [0.59, 0.58])
                rt.access.tick()
                self.assertEqual(rt.access.snapshot('operator')['operations'][0]['state'], 'open')
                self.assertTrue(rt.mechanism_is_open('corridor_elevator'))
                ev_open = rt.portal_mechanism_evidence('portal-elev')
                self.assertEqual(ev_open['state'], 'mechanism_open')
                self.assertTrue(rt.mechanism_remains_open(ev_open))

                # If right_opening subsequently drifts/jams back to 0.45 during crossing, remains_open drops False!
                push_joint_state(['left_opening', 'right_opening'], [0.60, 0.45])
                self.assertFalse(rt.mechanism_remains_open(ev_open))

    def test_jammed_multi_joint_timeout_interrupts_and_commands_conservative_hold(self):
        now = [10.0]
        cmd = Mock()
        dev = DoorDevice(
            id='corridor_elevator',
            name='Elevador',
            target_topic='/nara_door_lab/corridor_elevator/target',
            feedback_topic='/world/nara_door_lab/model/corridor_elevator/joint_state',
            joint_names=('left_opening', 'right_opening'),
            open_position=0.60,
            requires_password=False,
        )
        access = DoorAccess(
            [dev],
            cmd,
            resolve=lambda d, o: {'map_id': 'm1', 'epoch': 1},
            clock=lambda: now[0],
            timeout=10.0,
        )
        access.observe('corridor_elevator', {'left_opening': 0.0, 'right_opening': 0.0})
        op = access.start('corridor_elevator', 'op', None, 'portal-elev')
        self.assertEqual(op['state'], 'opening')
        cmd.assert_called_once_with('corridor_elevator', 0.60)

        # Jammed right leaf at 0.12 past timeout triggers interrupted + conservative hold at 0.12.
        now[0] += 11.0
        access.observe('corridor_elevator', {'left_opening': 0.60, 'right_opening': 0.12})
        access.tick()
        final_op = access.snapshot('op')['operations'][0]
        self.assertEqual(final_op['state'], 'interrupted')
        self.assertEqual(cmd.call_count, 2)
        self.assertAlmostEqual(cmd.call_args.args[1], 0.12)

    def test_passwordless_device_enforces_concurrent_inflight_cap_and_failure_and_start_rate_limits(self):
        from concurrent.futures import ThreadPoolExecutor

        dev = DoorDevice(
            id='corridor_elevator',
            name='Elevador',
            target_topic='/nara_door_lab/corridor_elevator/target',
            feedback_topic='/world/nara_door_lab/model/corridor_elevator/joint_state',
            joint_names=('left_opening', 'right_opening'),
            open_position=0.60,
            requires_password=False,
        )

        # 1) Concurrent inflight cap (< 5 simultaneous resolve() calls) on requires_password=False.
        now = [100.0]
        cmd = Mock()
        active_lock = threading.Lock()
        active_resolve = [0]
        peak_resolve = [0]
        all_four_entered = threading.Event()
        release = threading.Event()

        def blocking_resolve(_dev_id, obs_id):
            with active_lock:
                active_resolve[0] += 1
                peak_resolve[0] = max(peak_resolve[0], active_resolve[0])
                if active_resolve[0] >= 4:
                    all_four_entered.set()
            release.wait(2.0)
            with active_lock:
                active_resolve[0] -= 1
            return {'map_id': 'm1', 'epoch': 1} if obs_id == 'valid' else None

        access = DoorAccess([dev], cmd, resolve=blocking_resolve, clock=lambda: now[0])
        access.observe('corridor_elevator', {'left_opening': 0.0, 'right_opening': 0.0})

        def fire_request(idx: int) -> str:
            if idx >= 4:
                all_four_entered.wait(1.0)
            try:
                access.start('corridor_elevator', f'u-{idx}', None, 'unbound')
                return 'ok'
            except ValueError as exc:
                return str(exc)

        with ThreadPoolExecutor(8) as pool:
            futs = [pool.submit(fire_request, i) for i in range(8)]
            self.assertTrue(all_four_entered.wait(1.5))
            release.set()
            results = [f.result(timeout=2.0) for f in futs]

        self.assertLess(peak_resolve[0], 5)
        self.assertEqual(peak_resolve[0], 4)
        self.assertTrue(any('Aguarde' in msg for msg in results), results)

        # 2) Repeated failed resolve() attempts throttle passwordless device for 60 s.
        now2 = [200.0]
        allow_resolve = [False]
        access2 = DoorAccess(
            [dev],
            cmd,
            resolve=lambda _d, _o: {'map_id': 'm1', 'epoch': 1} if allow_resolve[0] else None,
            clock=lambda: now2[0],
        )
        access2.observe('corridor_elevator', {'left_opening': 0.0, 'right_opening': 0.0})
        for _ in range(5):
            with self.assertRaises(ValueError):
                access2.start('corridor_elevator', 'op', None, 'bad-obs')
        allow_resolve[0] = True
        with self.assertRaisesRegex(ValueError, 'Aguarde'):
            access2.start('corridor_elevator', 'op', None, 'valid-obs')
        # Recovers cleanly after 60 s cooldown window.
        now2[0] += 61.0
        access2.observe('corridor_elevator', {'left_opening': 0.0, 'right_opening': 0.0})
        op_ok = access2.start('corridor_elevator', 'op', None, 'valid-obs')
        self.assertEqual(op_ok['state'], 'opening')
        access2.cancel(op_ok['id'], 'op')

        # 3) Tight open -> cancel -> open ROS actuation loop is capped per 60 s.
        now3 = [300.0]
        cmd3 = Mock()
        access3 = DoorAccess(
            [dev],
            cmd3,
            resolve=lambda _d, _o: {'map_id': 'm1', 'epoch': 1},
            clock=lambda: now3[0],
        )
        for _ in range(5):
            access3.observe('corridor_elevator', {'left_opening': 0.0, 'right_opening': 0.0})
            op = access3.start('corridor_elevator', 'op', None, 'valid-obs')
            access3.cancel(op['id'], 'op')
        access3.observe('corridor_elevator', {'left_opening': 0.0, 'right_opening': 0.0})
        with self.assertRaisesRegex(ValueError, 'Aguarde'):
            access3.start('corridor_elevator', 'op', None, 'valid-obs')
        now3[0] += 61.0
        access3.observe('corridor_elevator', {'left_opening': 0.0, 'right_opening': 0.0})
        self.assertEqual(access3.start('corridor_elevator', 'op', None, 'valid-obs')['state'], 'opening')


class DoorLabManifestNormalizationAndDeadCodeTests(unittest.TestCase):
    """Critical #4: normalized nara_door_lab.json manifest matching SDF limits & dead code removal."""

    def test_manifest_joints_limits_and_motorized_topics_match_sdf_and_launch(self):
        world_path = NARA_SIM_ROOT / 'src/smartwheelchair/worlds/nara_door_lab.world'
        manifest_path = NARA_SIM_ROOT / 'src/smartwheelchair/worlds/nara_door_lab.json'
        world = ET.parse(world_path).getroot().find('world')
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        fixtures = {f['id']: f for f in manifest['fixtures']}
        self.assertEqual(
            set(fixtures),
            {
                'laboratory_access',
                'gallery_glass',
                'classroom_swing',
                'restroom_swing',
                'emergency_exit_door',
                'corridor_elevator',
                'kitchen_interior_double',
            },
        )

        expected_motorized = {'laboratory_access', 'corridor_elevator'}
        for fid, fix in fixtures.items():
            model = world.find(f"model[@name='{fid}']")
            self.assertIsNotNone(model, fid)
            self.assertIsInstance(fix.get('motorized'), bool, fid)
            self.assertEqual(fix['motorized'], fid in expected_motorized, fid)
            controllers = model.findall("plugin[@name='gz::sim::systems::JointPositionController']")
            if fix['motorized']:
                self.assertEqual(fix['target_topic'], f'/nara_door_lab/{fid}/target')
                self.assertEqual(len(controllers), len(fix['joints']), fid)
            else:
                self.assertIsNone(fix.get('target_topic'), f'{fid} is passive and must not advertise target_topic')
                self.assertEqual(len(controllers), 0, fid)

            self.assertIsInstance(fix.get('joints'), list, fid)
            self.assertGreaterEqual(len(fix['joints']), 1, fid)
            self.assertEqual(fix['joint'], fix['joints'][0]['name'])
            for jspec in fix['joints']:
                self.assertEqual(set(jspec), {'name', 'closed', 'open'})
                sdf_joint = model.find(f"joint[@name='{jspec['name']}']")
                self.assertIsNotNone(sdf_joint, f"{fid}/{jspec['name']}")
                lower = float(sdf_joint.findtext('axis/limit/lower'))
                upper = float(sdf_joint.findtext('axis/limit/upper'))
                self.assertAlmostEqual(float(jspec['closed']), lower, places=4, msg=f"{fid}/{jspec['name']} closed")
                self.assertAlmostEqual(float(jspec['open']), upper, places=4, msg=f"{fid}/{jspec['name']} open")

        # Specifically check kitchen_interior_double opening_a upper limit is 1.00 (NOT 1.45).
        kitchen = fixtures['kitchen_interior_double']
        self.assertEqual(
            kitchen['joints'],
            [
                {'name': 'opening_a', 'closed': -0.45, 'open': 1.0},
                {'name': 'opening_b', 'closed': 0, 'open': 1.45},
            ],
        )
        self.assertEqual(kitchen['open'], {'opening_a': 1.0, 'opening_b': 1.45})

        # Verify door_lab.launch.py bridges target_topic ONLY for motorized doors.
        launch_mod = runpy.run_path(str(NARA_SIM_ROOT / 'src/smartwheelchair/launch/door_lab.launch.py'))
        with patch(
            'ament_index_python.packages.get_package_share_directory',
            return_value=str(NARA_SIM_ROOT / 'src/smartwheelchair'),
        ):
            ld = launch_mod['generate_launch_description']()
        bridge_node = next(e for e in ld.entities if getattr(e, '_Node__node_name', None) == 'door_fixture_bridge')
        bridge_args = [str(a[0].perform(None)) if isinstance(a, list) else str(a) for a in bridge_node._Node__arguments]
        target_bridges = [b for b in bridge_args if '/target@' in b]
        state_bridges = [b for b in bridge_args if '/joint_state@' in b]
        self.assertEqual(len(target_bridges), 2)
        self.assertTrue(any('/nara_door_lab/laboratory_access/target@' in b for b in target_bridges))
        self.assertTrue(any('/nara_door_lab/corridor_elevator/target@' in b for b in target_bridges))
        self.assertEqual(len(state_bridges), 7)

    def test_generate_research_world_has_no_dead_wall_end_branches(self):
        src = (REPO_ROOT / 'nara-sim/tools/generate_research_world.py').read_text(encoding='utf-8')
        self.assertNotIn('wall_end_-6"', src)
        self.assertNotIn('wall_end_30"', src)
        world = ET.parse(NARA_SIM_ROOT / 'src/smartwheelchair/worlds/nara_research.world').getroot().find('world')
        wall_finishes = world.find("model[@name='arch_wall_finishes']/link")
        visual_names = {v.get('name') for v in wall_finishes.findall('visual')}
        for expected in (
            'baseboard_wall_end_-6_n_p',
            'baseboard_wall_end_-6_s_p',
            'baseboard_wall_end_30_n_n',
            'baseboard_wall_end_30_s_n',
        ):
            self.assertIn(expected, visual_names)


if __name__ == '__main__':
    unittest.main()
