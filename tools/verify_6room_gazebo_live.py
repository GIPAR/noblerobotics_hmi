#!/usr/bin/env python3
"""Live non-destructive verifier for the 6-room Gazebo simulation (nara_research_sim).

Verifies:
1. World metadata integrity in nara_research.json & nara_door_lab.json (6 rooms,
   4 human avatars, continuous handrails, narrow 0.70 m restroom door, 7 articulated
   doors / 9 joints).
2. Running container health and live ROS 2 topic graph in nara_research_sim (read-only).
3. Live finite samples from all 7 articulated door joint_state topics (9 joints),
   /clock advancing (dt > 0), /noblenara/alfa/{odom,scan,scan_filtered,scan_rear},
   /noblenara/alfa/camera_link/{image,depth_image,camera_info}, and TF chain
   noblenara/alfa/odom -> noblenara/alfa/robot_footprint (plus optical camera chain).
4. Zero-crash live perception ingestion running DoorVisionDetector inside a read-only
   nara-hmi:vision container on the freshly captured live RGB-D frame.

Supports --check-only-world for CI environments where Gazebo is not running.
NEVER moves, resets, stops, or modifies the running Gazebo container.
"""

from __future__ import annotations

import argparse
import base64
import datetime as dt
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = REPO_ROOT / "data" / "eval" / "sim_6room_live_e2e.json"
WORLDS_DIR = REPO_ROOT / "nara-sim" / "src" / "smartwheelchair" / "worlds"
RESEARCH_JSON = WORLDS_DIR / "nara_research.json"
DOOR_LAB_JSON = WORLDS_DIR / "nara_door_lab.json"
RESEARCH_WORLD = WORLDS_DIR / "nara_research.world"
DOOR_LAB_WORLD = WORLDS_DIR / "nara_door_lab.world"

EXPECTED_ROOMS = [
    ("Sala de aula", (0.0, 8.0), "101"),
    ("Cozinha / Copa", (12.0, 8.0), "102"),
    ("Laboratório GIPAR", (24.0, 8.0), "103"),
    ("Convivência", (0.0, -8.0), "104"),
    ("Rampas", (12.0, -8.0), "105"),
    ("Banheiro / área de serviço", (24.0, -8.0), "106"),
]

EXPECTED_AVATARS = {
    "person_lounge_visitor",
    "person_classroom_teacher",
    "person_kitchen_washing",
    "person_lab_technician",
}

EXPECTED_HANDRAILS = {
    "corridor_handrails",
    "ramp_handrails",
    "service_stair_rail",
}

EXPECTED_DOORS: dict[str, dict[str, Any]] = {
    "classroom_swing": {"kind": "hinged", "joints": ["opening"]},
    "corridor_elevator": {"kind": "elevator_biparting", "joints": ["left_opening", "right_opening"]},
    "emergency_exit_door": {"kind": "hinged_panic_bar", "joints": ["opening"]},
    "gallery_glass": {"kind": "glass_sliding", "joints": ["opening"]},
    "kitchen_interior_double": {"kind": "double_hinged", "joints": ["opening_a", "opening_b"]},
    "laboratory_access": {"kind": "automatic", "joints": ["opening"]},
    "restroom_swing": {"kind": "hinged_narrow", "joints": ["opening"], "clear_width_m": 0.7},
}

REQUIRED_TOPICS = [
    "/clock",
    "/tf",
    "/tf_static",
    "/noblenara/alfa/odom",
    "/noblenara/alfa/scan",
    "/noblenara/alfa/scan_filtered",
    "/noblenara/alfa/scan_rear",
    "/noblenara/alfa/camera_link/image",
    "/noblenara/alfa/camera_link/depth_image",
    "/noblenara/alfa/camera_link/camera_info",
    "/noblenara/alfa/camera_user",
    "/noblenara/alfa/joint_states",
] + [f"/world/nara_door_lab/model/{door}/joint_state" for door in sorted(EXPECTED_DOORS)]


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat().replace("+00:00", "Z")


def verify_world_metadata() -> dict[str, Any]:
    errors: list[str] = []
    if not RESEARCH_JSON.is_file():
        errors.append(f"Missing {RESEARCH_JSON}")
    if not DOOR_LAB_JSON.is_file():
        errors.append(f"Missing {DOOR_LAB_JSON}")
    if not RESEARCH_WORLD.is_file() or RESEARCH_WORLD.stat().st_size == 0:
        errors.append(f"Missing or empty {RESEARCH_WORLD}")
    if not DOOR_LAB_WORLD.is_file() or DOOR_LAB_WORLD.stat().st_size == 0:
        errors.append(f"Missing or empty {DOOR_LAB_WORLD}")
    if errors:
        return {"passed": False, "errors": errors}

    research = json.loads(RESEARCH_JSON.read_text(encoding="utf-8"))
    door_lab = json.loads(DOOR_LAB_JSON.read_text(encoding="utf-8"))

    rooms = research.get("rooms") or []
    rooms_by_name = {r.get("name"): r for r in rooms if isinstance(r, dict)}
    verified_rooms = []
    for name, expected_center, code in EXPECTED_ROOMS:
        room = rooms_by_name.get(name)
        if not room:
            errors.append(f"Missing room {code} ({name}) in nara_research.json")
            continue
        center = room.get("center")
        if not (
            isinstance(center, list)
            and len(center) == 2
            and math.isclose(float(center[0]), expected_center[0], abs_tol=0.1)
            and math.isclose(float(center[1]), expected_center[1], abs_tol=0.1)
        ):
            errors.append(f"Unexpected center for room {name}: {center} != {list(expected_center)}")
        verified_rooms.append({"code": code, "name": name, "center": center})

    if len(rooms) != 6:
        errors.append(f"Expected 6 rooms in nara_research.json, found {len(rooms)}")

    objects = research.get("objects") or []
    objects_by_id = {o.get("id"): o for o in objects if isinstance(o, dict) and o.get("id")}

    avatars = sorted(oid for oid in objects_by_id if oid.startswith("person_"))
    if set(avatars) != EXPECTED_AVATARS:
        errors.append(f"Human avatars mismatch: found {avatars}, expected {sorted(EXPECTED_AVATARS)}")

    handrails = sorted(oid for oid in EXPECTED_HANDRAILS if oid in objects_by_id)
    missing_handrails = sorted(EXPECTED_HANDRAILS - set(handrails))
    if missing_handrails:
        errors.append(f"Missing handrails in nara_research.json: {missing_handrails}")

    ramps = [oid for oid in ("gentle_ramp", "steep_ramp") if oid in objects_by_id]
    if len(ramps) != 2:
        errors.append(f"Missing NBR ramp objects in nara_research.json: found {ramps}")

    landmarks = {lm.get("name"): lm.get("center") for lm in (research.get("landmarks") or []) if isinstance(lm, dict)}
    for required_lm in ("Elevador", "Saída de emergência"):
        if required_lm not in landmarks:
            errors.append(f"Missing landmark {required_lm} in nara_research.json")

    fixtures = door_lab.get("fixtures") or []
    fixtures_by_id = {f.get("id"): f for f in fixtures if isinstance(f, dict) and f.get("id")}
    if set(fixtures_by_id.keys()) != set(EXPECTED_DOORS.keys()):
        errors.append(
            f"Door fixtures mismatch: found {sorted(fixtures_by_id.keys())}, expected {sorted(EXPECTED_DOORS.keys())}"
        )

    total_joints = 0
    door_summary: dict[str, Any] = {}
    for door_id, spec in sorted(EXPECTED_DOORS.items()):
        fixture = fixtures_by_id.get(door_id)
        if not fixture:
            continue
        if fixture.get("kind") != spec["kind"]:
            errors.append(f"Door {door_id} kind mismatch: {fixture.get('kind')} != {spec['kind']}")
        joint_names = [j.get("name") for j in (fixture.get("joints") or []) if isinstance(j, dict)]
        if joint_names != spec["joints"]:
            errors.append(f"Door {door_id} joints mismatch: {joint_names} != {spec['joints']}")
        total_joints += len(joint_names)
        if "clear_width_m" in spec:
            actual_w = fixture.get("clear_width_m")
            if actual_w is None or not math.isclose(float(actual_w), float(spec["clear_width_m"]), abs_tol=1e-3):
                errors.append(f"Door {door_id} clear_width_m mismatch: {actual_w} != {spec['clear_width_m']}")
        door_summary[door_id] = {
            "kind": fixture.get("kind"),
            "joints": joint_names,
            "clear_width_m": fixture.get("clear_width_m"),
            "motorized": fixture.get("motorized"),
        }

    if total_joints != 9:
        errors.append(f"Expected 9 articulated door joints across 7 doors, found {total_joints}")

    if research.get("purpose") != "ground_truth_only_not_perception":
        errors.append(f"Unexpected nara_research.json purpose: {research.get('purpose')}")
    if door_lab.get("purpose") != "simulation_fixture_only_not_perception":
        errors.append(f"Unexpected nara_door_lab.json purpose: {door_lab.get('purpose')}")

    return {
        "passed": len(errors) == 0,
        "errors": errors,
        "area_m2": research.get("area_m2"),
        "extent_m": research.get("extent_m"),
        "rooms_count": len(rooms),
        "rooms": verified_rooms,
        "landmarks": landmarks,
        "human_avatars_count": len(avatars),
        "human_avatars": avatars,
        "handrails": handrails,
        "ramps": ramps,
        "articulated_doors_count": len(fixtures_by_id),
        "articulated_joints_count": total_joints,
        "narrow_restroom_door_m": (fixtures_by_id.get("restroom_swing") or {}).get("clear_width_m"),
        "doors": door_summary,
        "world_files": {
            "nara_research.world_bytes": RESEARCH_WORLD.stat().st_size,
            "nara_door_lab.world_bytes": DOOR_LAB_WORLD.stat().st_size,
        },
    }


def check_container_health(container: str) -> dict[str, Any]:
    try:
        proc = subprocess.run(
            [
                "docker",
                "inspect",
                "--format",
                "{{.State.Running}}|{{.State.Status}}|{{.Config.Image}}|{{.HostConfig.NetworkMode}}",
                container,
            ],
            capture_output=True,
            text=True,
            timeout=15,
        )
    except subprocess.TimeoutExpired as exc:
        return {
            "passed": False,
            "container": container,
            "error": f"docker inspect timed out after {exc.timeout}s",
        }
    if proc.returncode != 0:
        return {
            "passed": False,
            "container": container,
            "error": (proc.stderr or proc.stdout or "docker inspect failed").strip(),
        }
    parts = proc.stdout.strip().split("|")
    running = len(parts) >= 1 and parts[0].lower() == "true"
    status = parts[1] if len(parts) > 1 else "unknown"
    image = parts[2] if len(parts) > 2 else "unknown"
    network_mode = parts[3] if len(parts) > 3 else "unknown"
    return {
        "passed": running and status == "running",
        "container": container,
        "running": running,
        "status": status,
        "image": image,
        "network_mode": network_mode,
    }


def check_ros_topic_graph(container: str) -> dict[str, Any]:
    cmd = [
        "docker",
        "exec",
        container,
        "bash",
        "-c",
        "source /opt/ros/jazzy/setup.bash && ros2 topic list -t",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
    except subprocess.TimeoutExpired as exc:
        return {
            "passed": False,
            "error": f"ros2 topic list timed out after {exc.timeout}s",
        }
    if proc.returncode != 0:
        return {
            "passed": False,
            "error": (proc.stderr or proc.stdout or "ros2 topic list failed").strip(),
        }
    topics: dict[str, str] = {}
    for raw in proc.stdout.splitlines():
        line = raw.strip()
        if not line:
            continue
        if " [" in line and line.endswith("]"):
            name, typ = line.split(" [", 1)
            topics[name.strip()] = typ[:-1].strip()
        else:
            topics[line] = ""

    missing = [t for t in REQUIRED_TOPICS if t not in topics]
    door_topics = {
        door: f"/world/nara_door_lab/model/{door}/joint_state" in topics
        for door in sorted(EXPECTED_DOORS)
    }
    return {
        "passed": len(missing) == 0,
        "total_topics": len(topics),
        "required_topics_count": len(REQUIRED_TOPICS),
        "missing_topics": missing,
        "door_topics_present": door_topics,
    }


ROS_LIVE_PROBE_SCRIPT = r"""
import base64
import io
import json
import math
import sys
import time
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from nav_msgs.msg import Odometry
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import CameraInfo, Image, JointState, LaserScan
from tf2_msgs.msg import TFMessage

TIMEOUT_S = float(sys.argv[1]) if len(sys.argv) > 1 else 12.0

DOORS = {
    "classroom_swing": ["opening"],
    "corridor_elevator": ["left_opening", "right_opening"],
    "emergency_exit_door": ["opening"],
    "gallery_glass": ["opening"],
    "kitchen_interior_double": ["opening_a", "opening_b"],
    "laboratory_access": ["opening"],
    "restroom_swing": ["opening"],
}


def norm_frame(name: str) -> str:
    return (name or "").lstrip("/")


def quat_to_matrix(t, q):
    tx, ty, tz = float(t[0]), float(t[1]), float(t[2])
    qx, qy, qz, qw = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if not math.isfinite(n) or n < 1e-9:
        raise ValueError("Invalid quaternion norm")
    qx, qy, qz, qw = qx / n, qy / n, qz / n, qw / n
    mat = np.eye(4, dtype=np.float64)
    mat[0, 0] = 1.0 - 2.0 * (qy * qy + qz * qz)
    mat[0, 1] = 2.0 * (qx * qy - qz * qw)
    mat[0, 2] = 2.0 * (qx * qz + qy * qw)
    mat[1, 0] = 2.0 * (qx * qy + qz * qw)
    mat[1, 1] = 1.0 - 2.0 * (qx * qx + qz * qz)
    mat[1, 2] = 2.0 * (qy * qz - qx * qw)
    mat[2, 0] = 2.0 * (qx * qz - qy * qw)
    mat[2, 1] = 2.0 * (qy * qz + qx * qw)
    mat[2, 2] = 1.0 - 2.0 * (qx * qx + qy * qy)
    mat[0, 3] = tx
    mat[1, 3] = ty
    mat[2, 3] = tz
    return mat


def resolve_tf_chain(edges: dict, source_parent: str, target_child: str):
    # Find transform T_{source_parent <- target_child} via BFS on directed TF tree.
    adj = {}
    for (p, c), mat in edges.items():
        adj.setdefault(p, []).append((c, mat))
        adj.setdefault(c, []).append((p, np.linalg.inv(mat)))
    queue = [(source_parent, np.eye(4, dtype=np.float64), [source_parent])]
    visited = {source_parent}
    while queue:
        cur, acc, path = queue.pop(0)
        if cur == target_child:
            return acc, path
        for nxt, step in adj.get(cur, []):
            if nxt not in visited:
                visited.add(nxt)
                queue.append((nxt, acc @ step, path + [nxt]))
    return None, None


rclpy.init()
node = Node("nara_live_6room_verifier_ro")
best_effort = QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT)
static_qos = QoSProfile(depth=100, durability=DurabilityPolicy.TRANSIENT_LOCAL)

clocks = []
tfs = {}
got = {}


def cb_clock(msg: Clock):
    clocks.append(float(msg.clock.sec) + float(msg.clock.nanosec) * 1e-9)


def cb_tf(msg: TFMessage):
    for tf in msg.transforms:
        p = norm_frame(tf.header.frame_id)
        c = norm_frame(tf.child_frame_id)
        tr = tf.transform.translation
        ro = tf.transform.rotation
        if all(math.isfinite(v) for v in (tr.x, tr.y, tr.z, ro.x, ro.y, ro.z, ro.w)):
            try:
                tfs[(p, c)] = quat_to_matrix((tr.x, tr.y, tr.z), (ro.x, ro.y, ro.z, ro.w))
            except ValueError:
                pass


node.create_subscription(Clock, "/clock", cb_clock, best_effort)
node.create_subscription(TFMessage, "/tf", cb_tf, 50)
node.create_subscription(TFMessage, "/tf_static", cb_tf, static_qos)
node.create_subscription(Odometry, "/noblenara/alfa/odom", lambda m: got.setdefault("odom", m), 10)
node.create_subscription(LaserScan, "/noblenara/alfa/scan", lambda m: got.setdefault("scan", m), best_effort)
node.create_subscription(
    LaserScan, "/noblenara/alfa/scan_filtered", lambda m: got.setdefault("scan_filtered", m), best_effort
)
node.create_subscription(LaserScan, "/noblenara/alfa/scan_rear", lambda m: got.setdefault("scan_rear", m), best_effort)
node.create_subscription(Image, "/noblenara/alfa/camera_link/image", lambda m: got.setdefault("rgb", m), best_effort)
node.create_subscription(
    Image, "/noblenara/alfa/camera_link/depth_image", lambda m: got.setdefault("depth", m), best_effort
)
node.create_subscription(
    CameraInfo, "/noblenara/alfa/camera_link/camera_info", lambda m: got.setdefault("cinfo", m), best_effort
)
for door_id in DOORS:
    topic = f"/world/nara_door_lab/model/{door_id}/joint_state"
    node.create_subscription(JointState, topic, lambda m, k=door_id: got.setdefault(f"door:{k}", m), best_effort)

required_keys = {"odom", "scan", "scan_filtered", "scan_rear", "rgb", "depth", "cinfo"} | {
    f"door:{d}" for d in DOORS
}

t0 = time.monotonic()
while time.monotonic() - t0 < TIMEOUT_S:
    rclpy.spin_once(node, timeout_sec=0.05)
    clock_ok = len(clocks) >= 3 and (clocks[-1] - clocks[0]) > 0.15
    odom_tf, _ = resolve_tf_chain(tfs, "noblenara/alfa/odom", "noblenara/alfa/robot_footprint")
    cam_tf, _ = resolve_tf_chain(tfs, "noblenara/alfa/odom", "noblenara/alfa/camera_optical_link")
    if clock_ok and required_keys.issubset(got.keys()) and odom_tf is not None and cam_tf is not None:
        break

elapsed_s = round(time.monotonic() - t0, 3)

errors = []
report = {"elapsed_s": elapsed_s}

# 1. /clock
clock_dt = (clocks[-1] - clocks[0]) if len(clocks) >= 2 else 0.0
clock_monotonic = all(clocks[i] <= clocks[i + 1] + 1e-6 for i in range(len(clocks) - 1))
clock_passed = len(clocks) >= 2 and math.isfinite(clock_dt) and clock_dt > 0.0 and clock_monotonic
if not clock_passed:
    errors.append(f"/clock did not advance cleanly (samples={len(clocks)}, dt={clock_dt})")
report["clock"] = {
    "passed": clock_passed,
    "samples": len(clocks),
    "first_s": round(clocks[0], 4) if clocks else None,
    "last_s": round(clocks[-1], 4) if clocks else None,
    "dt_s": round(clock_dt, 4),
    "monotonic": clock_monotonic,
}

# 2. /noblenara/alfa/odom
odom = got.get("odom")
if odom is None:
    errors.append("No message received on /noblenara/alfa/odom")
    report["odom"] = {"passed": False}
else:
    p = odom.pose.pose.position
    q = odom.pose.pose.orientation
    vals = [p.x, p.y, p.z, q.x, q.y, q.z, q.w]
    q_norm = math.sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w)
    odom_passed = all(math.isfinite(v) for v in vals) and abs(q_norm - 1.0) < 1e-2
    if not odom_passed:
        errors.append(f"Invalid odom pose or quaternion norm={q_norm}")
    yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
    report["odom"] = {
        "passed": odom_passed,
        "frame_id": norm_frame(odom.header.frame_id),
        "child_frame_id": norm_frame(odom.child_frame_id),
        "x": round(float(p.x), 4),
        "y": round(float(p.y), 4),
        "z": round(float(p.z), 4),
        "yaw_rad": round(float(yaw), 4),
        "quat_norm": round(q_norm, 6),
    }

# 3. LaserScans (front, filtered, rear)
def analyze_scan(name: str, msg):
    if msg is None:
        errors.append(f"No message received on /noblenara/alfa/{name}")
        return {"passed": False}
    arr = np.asarray(msg.ranges, dtype=np.float32)
    valid = arr[np.isfinite(arr) & (arr >= msg.range_min) & (arr <= msg.range_max)]
    ratio = float(valid.size) / float(arr.size) if arr.size > 0 else 0.0
    passed = arr.size > 0 and valid.size > 0 and msg.range_max > msg.range_min > 0.0
    if not passed:
        errors.append(f"Invalid LaserScan on /noblenara/alfa/{name}: total={arr.size}, valid={valid.size}")
    return {
        "passed": passed,
        "frame_id": norm_frame(msg.header.frame_id),
        "beams": int(arr.size),
        "valid_beams": int(valid.size),
        "valid_ratio": round(ratio, 4),
        "range_min_m": round(float(msg.range_min), 4),
        "range_max_m": round(float(msg.range_max), 4),
        "min_hit_m": round(float(valid.min()), 4) if valid.size else None,
        "median_hit_m": round(float(np.median(valid)), 4) if valid.size else None,
    }


report["scan"] = analyze_scan("scan", got.get("scan"))
report["scan_filtered"] = analyze_scan("scan_filtered", got.get("scan_filtered"))
report["scan_rear"] = analyze_scan("scan_rear", got.get("scan_rear"))

# 4. RGB image
rgb_msg = got.get("rgb")
rgb_arr = None
if rgb_msg is None:
    errors.append("No message received on /noblenara/alfa/camera_link/image")
    report["camera_rgb"] = {"passed": False}
else:
    ch = 3 if rgb_msg.encoding in ("rgb8", "bgr8") else 4 if rgb_msg.encoding in ("rgba8", "bgra8") else 1
    expected_bytes = rgb_msg.width * rgb_msg.height * ch
    raw = np.frombuffer(rgb_msg.data, dtype=np.uint8)
    if raw.size >= expected_bytes and rgb_msg.width > 0 and rgb_msg.height > 0 and ch >= 3:
        img = raw[:expected_bytes].reshape(rgb_msg.height, rgb_msg.width, ch)[:, :, :3]
        if rgb_msg.encoding.startswith("bgr"):
            img = img[:, :, ::-1].copy()
        rgb_arr = img
        var = float(np.var(img.astype(np.float32)))
        mean = float(np.mean(img.astype(np.float32)))
        passed = math.isfinite(var) and var > 0.0
        if not passed:
            errors.append(f"Blank or invalid RGB frame (variance={var})")
        report["camera_rgb"] = {
            "passed": passed,
            "width": int(rgb_msg.width),
            "height": int(rgb_msg.height),
            "encoding": rgb_msg.encoding,
            "frame_id": norm_frame(rgb_msg.header.frame_id),
            "variance": round(var, 2),
            "mean_luma": round(mean, 2),
        }
    else:
        errors.append(f"Unexpected RGB buffer size={raw.size} for {rgb_msg.width}x{rgb_msg.height} {rgb_msg.encoding}")
        report["camera_rgb"] = {"passed": False}

# 5. Depth image
depth_msg = got.get("depth")
depth_arr = None
if depth_msg is None:
    errors.append("No message received on /noblenara/alfa/camera_link/depth_image")
    report["camera_depth"] = {"passed": False}
else:
    if depth_msg.encoding == "32FC1":
        raw_d = np.frombuffer(depth_msg.data, dtype=np.float32)
        if raw_d.size >= depth_msg.width * depth_msg.height and depth_msg.width > 0 and depth_msg.height > 0:
            depth_arr = raw_d[: depth_msg.width * depth_msg.height].reshape(depth_msg.height, depth_msg.width).copy()
    elif depth_msg.encoding == "16UC1":
        raw_d = np.frombuffer(depth_msg.data, dtype=np.uint16)
        if raw_d.size >= depth_msg.width * depth_msg.height and depth_msg.width > 0 and depth_msg.height > 0:
            depth_arr = (
                raw_d[: depth_msg.width * depth_msg.height]
                .reshape(depth_msg.height, depth_msg.width)
                .astype(np.float32)
                * 1e-3
            )
    if depth_arr is None:
        errors.append(f"Unsupported/invalid depth frame encoding={depth_msg.encoding}")
        report["camera_depth"] = {"passed": False}
    else:
        valid_mask = np.isfinite(depth_arr) & (depth_arr > 0.1) & (depth_arr < 25.0)
        valid_ratio = float(valid_mask.mean())
        valid_vals = depth_arr[valid_mask]
        registered_match = rgb_arr is not None and depth_arr.shape[:2] == rgb_arr.shape[:2]
        passed = valid_ratio > 0.0 and valid_vals.size > 0 and registered_match
        if not passed:
            errors.append(f"Invalid registered depth: ratio={valid_ratio}, registered_match={registered_match}")
        report["camera_depth"] = {
            "passed": passed,
            "width": int(depth_msg.width),
            "height": int(depth_msg.height),
            "encoding": depth_msg.encoding,
            "frame_id": norm_frame(depth_msg.header.frame_id),
            "registered_to_rgb": registered_match,
            "valid_finite_ratio": round(valid_ratio, 4),
            "min_depth_m": round(float(valid_vals.min()), 4) if valid_vals.size else None,
            "median_depth_m": round(float(np.median(valid_vals)), 4) if valid_vals.size else None,
            "max_depth_m": round(float(valid_vals.max()), 4) if valid_vals.size else None,
        }

# 6. CameraInfo
cinfo = got.get("cinfo")
k_mat = None
if cinfo is None:
    errors.append("No message received on /noblenara/alfa/camera_link/camera_info")
    report["camera_info"] = {"passed": False}
else:
    k_mat = np.asarray(cinfo.k, dtype=np.float64).reshape(3, 3)
    fx, fy, cx, cy = float(k_mat[0, 0]), float(k_mat[1, 1]), float(k_mat[0, 2]), float(k_mat[1, 2])
    passed = (
        np.all(np.isfinite(k_mat))
        and fx > 10.0
        and fy > 10.0
        and 0.0 < cx < float(cinfo.width)
        and 0.0 < cy < float(cinfo.height)
        and abs(float(k_mat[2, 2]) - 1.0) < 1e-6
    )
    if not passed:
        errors.append(f"Invalid camera_info K matrix: {k_mat.tolist()}")
    report["camera_info"] = {
        "passed": passed,
        "width": int(cinfo.width),
        "height": int(cinfo.height),
        "frame_id": norm_frame(cinfo.header.frame_id),
        "fx": round(fx, 4),
        "fy": round(fy, 4),
        "cx": round(cx, 4),
        "cy": round(cy, 4),
    }

# 7. TF chain odom -> robot_footprint (and odom -> camera_optical_link)
odom_to_fp, odom_fp_path = resolve_tf_chain(tfs, "noblenara/alfa/odom", "noblenara/alfa/robot_footprint")
odom_to_cam, odom_cam_path = resolve_tf_chain(tfs, "noblenara/alfa/odom", "noblenara/alfa/camera_optical_link")
tf_passed = (
    odom_to_fp is not None
    and bool(np.all(np.isfinite(odom_to_fp)))
    and odom_to_cam is not None
    and bool(np.all(np.isfinite(odom_to_cam)))
)
if not tf_passed:
    errors.append(
        f"TF chain incomplete: odom->footprint={odom_fp_path}, odom->camera_optical={odom_cam_path}"
    )
report["tf_chain"] = {
    "passed": tf_passed,
    "odom_to_footprint_path": odom_fp_path,
    "odom_to_footprint_xyz": [round(float(v), 4) for v in odom_to_fp[:3, 3]] if odom_to_fp is not None else None,
    "odom_to_camera_optical_path": odom_cam_path,
    "odom_to_camera_optical_xyz": [round(float(v), 4) for v in odom_to_cam[:3, 3]] if odom_to_cam is not None else None,
    "total_tf_edges": len(tfs),
}

# 8. All 7 articulated door joint_state topics (9 joints total)
door_results = {}
verified_doors = 0
verified_joints = 0
for door_id, expected_joints in sorted(DOORS.items()):
    msg = got.get(f"door:{door_id}")
    if msg is None:
        errors.append(f"No live JointState received for door {door_id}")
        door_results[door_id] = {"passed": False, "joints": {}}
        continue
    names = list(msg.name)
    positions = [float(x) for x in msg.position]
    pos_map = {n: round(positions[i], 5) for i, n in enumerate(names) if i < len(positions)}
    missing_j = [j for j in expected_joints if j not in pos_map]
    finite_j = all(math.isfinite(pos_map[j]) for j in expected_joints if j in pos_map)
    d_passed = len(missing_j) == 0 and finite_j
    if not d_passed:
        errors.append(f"Door {door_id} invalid JointState: names={names}, missing={missing_j}")
    else:
        verified_doors += 1
        verified_joints += len(expected_joints)
    door_results[door_id] = {
        "passed": d_passed,
        "topic": f"/world/nara_door_lab/model/{door_id}/joint_state",
        "expected_joints": expected_joints,
        "live_positions": pos_map,
    }

report["articulated_doors"] = {
    "passed": verified_doors == 7 and verified_joints == 9,
    "verified_doors_count": verified_doors,
    "expected_doors_count": 7,
    "verified_joints_count": verified_joints,
    "expected_joints_count": 9,
    "doors": door_results,
}

# Pack live RGB-D + K + camera transform for downstream read-only DoorVisionDetector check.
npz_b64 = None
if rgb_arr is not None and depth_arr is not None and k_mat is not None and odom_to_cam is not None:
    buf = io.BytesIO()
    np.savez_compressed(buf, rgb=rgb_arr, depth=depth_arr, k=k_mat, transform=odom_to_cam)
    npz_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

report["passed"] = len(errors) == 0
report["errors"] = errors
report["rgbd_capture_npz_b64"] = npz_b64

node.destroy_node()
rclpy.shutdown()
print(json.dumps(report, ensure_ascii=False))
"""


def probe_live_ros_streams(container: str, timeout_s: float) -> tuple[dict[str, Any], bytes | None]:
    cmd = [
        "docker",
        "exec",
        "-i",
        container,
        "bash",
        "-c",
        f"source /opt/ros/jazzy/setup.bash && python3 - {timeout_s}",
    ]
    try:
        proc = subprocess.run(
            cmd,
            input=ROS_LIVE_PROBE_SCRIPT,
            capture_output=True,
            text=True,
            timeout=max(30.0, timeout_s + 20.0),
        )
    except subprocess.TimeoutExpired as exc:
        return (
            {
                "passed": False,
                "errors": [f"ROS live probe timed out after {exc.timeout}s"],
            },
            None,
        )
    if proc.returncode != 0:
        return (
            {
                "passed": False,
                "errors": [f"ROS live probe exited {proc.returncode}: {(proc.stderr or proc.stdout).strip()[:800]}"],
            },
            None,
        )
    # Parse last JSON line (ROS logging may emit warnings earlier on stdout/stderr)
    json_line = None
    for line in reversed(proc.stdout.splitlines()):
        stripped = line.strip()
        if stripped.startswith("{") and stripped.endswith("}"):
            json_line = stripped
            break
    if not json_line:
        return (
            {
                "passed": False,
                "errors": [f"ROS live probe returned no JSON payload: {proc.stdout[:400]}"],
            },
            None,
        )
    data = json.loads(json_line)
    b64 = data.pop("rgbd_capture_npz_b64", None)
    npz_bytes = base64.b64decode(b64) if b64 else None
    return data, npz_bytes


VISION_PROBE_SCRIPT = r"""
import json
import sys
import time
import numpy as np

sys.path.insert(0, "/workspace/nara-sim/src/smartwheelchair/scripts")
from nara_door_vision import DoorVisionDetector

packet = np.load("/capture/frame.npz")
rgb = packet["rgb"]
depth = packet["depth"]
k = packet["k"]
transform = packet["transform"]

t0 = time.perf_counter()
detector = DoorVisionDetector()
measured = detector.detect(rgb, depth, k, transform)
elapsed_ms = (time.perf_counter() - t0) * 1000.0

def summarize_item(item):
    out = {}
    for key in ("source", "component", "state", "leaf_state", "measurement_state", "width_m", "frame_span_m", "x", "y", "z", "blocking_surface_measured"):
        if key in item:
            val = item[key]
            out[key] = round(float(val), 4) if isinstance(val, (int, float)) and not isinstance(val, bool) else val
    return out

result = {
    "passed": True,
    "profile": detector.profile,
    "yolo_model_loaded": detector.model is not None,
    "detector_error": detector.error,
    "rgb_shape": list(rgb.shape),
    "depth_shape": list(depth.shape),
    "inference_ms": round(elapsed_ms, 2),
    "measured_doors_count": len(measured),
    "visual_candidates_count": len(detector.visual_candidates),
    "blocked_frames_count": len(detector.blocked_frames),
    "measured_doors": [summarize_item(d) for d in measured[:8]],
    "visual_candidates": [summarize_item(c) for c in detector.visual_candidates[:8]],
}
print(json.dumps(result, ensure_ascii=False))
"""


def _force_remove_container(container_name: str) -> None:
    try:
        subprocess.run(
            ["docker", "rm", "-f", container_name],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        pass


def run_door_vision_detector_readonly(vision_image: str, npz_bytes: bytes) -> dict[str, Any]:
    container_name = f"nara_verify_vision_{os.getpid()}_{uuid.uuid4().hex[:8]}"
    with tempfile.TemporaryDirectory(prefix="nara_live_rgbd_") as tmpdir:
        os.chmod(tmpdir, 0o755)
        frame_path = Path(tmpdir) / "frame.npz"
        frame_path.write_bytes(npz_bytes)
        os.chmod(frame_path, 0o644)
        cmd = [
            "docker",
            "run",
            "--rm",
            "-i",
            "--name",
            container_name,
            "--read-only",
            "--network",
            "none",
            "--tmpfs",
            "/tmp:rw,size=128m",
            "-v",
            f"{REPO_ROOT}:/workspace:ro",
            "-v",
            f"{tmpdir}:/capture:ro",
            vision_image,
            "python3",
            "-",
        ]
        needs_cleanup = True
        try:
            proc = subprocess.run(
                cmd,
                input=VISION_PROBE_SCRIPT,
                capture_output=True,
                text=True,
                timeout=60,
            )
            needs_cleanup = False
        except subprocess.TimeoutExpired as exc:
            _force_remove_container(container_name)
            needs_cleanup = False
            return {
                "passed": False,
                "image": vision_image,
                "error": f"DoorVisionDetector container timed out after {exc.timeout}s",
            }
        finally:
            if needs_cleanup:
                _force_remove_container(container_name)
        if proc.returncode != 0:
            return {
                "passed": False,
                "image": vision_image,
                "error": (proc.stderr or proc.stdout or f"vision container exited {proc.returncode}").strip()[:1000],
            }
        json_line = None
        for line in reversed(proc.stdout.splitlines()):
            stripped = line.strip()
            if stripped.startswith("{") and stripped.endswith("}"):
                json_line = stripped
                break
        if not json_line:
            return {
                "passed": False,
                "image": vision_image,
                "error": f"DoorVisionDetector returned no JSON: {proc.stdout[:400]}",
            }
        result = json.loads(json_line)
        result["image"] = vision_image
        result["read_only_container"] = True
        return result


def merge_eval_output(out_path: Path, section_key: str, section_data: dict[str, Any]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    merged: dict[str, Any] = {}
    if out_path.is_file():
        try:
            existing = json.loads(out_path.read_text(encoding="utf-8"))
            if isinstance(existing, dict):
                merged = existing
        except (OSError, json.JSONDecodeError):
            merged = {}
    merged[section_key] = section_data
    merged["updated_at"] = _utc_now()
    sub_passed = [
        bool(merged[k].get("passed"))
        for k in ("gazebo_6room_live", "playwright_real_chair_e2e")
        if isinstance(merged.get(k), dict)
    ]
    merged["passed"] = bool(sub_passed) and all(sub_passed)
    out_path.write_text(json.dumps(merged, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify live 6-room Gazebo simulation (read-only).")
    parser.add_argument(
        "--out",
        default=None,
        help=(
            f"Path to write/merge JSON verification summary (default: {DEFAULT_OUT} in live mode; "
            "omitted in --check-only-world unless explicitly provided)."
        ),
    )
    parser.add_argument("--container", default="nara_research_sim", help="Running Gazebo container name.")
    parser.add_argument("--vision-image", default="nara-hmi:vision", help="Docker image with DoorVisionDetector deps.")
    parser.add_argument("--timeout", type=float, default=12.0, help="ROS 2 live sampling timeout in seconds.")
    parser.add_argument(
        "--check-only-world",
        action="store_true",
        help="Only verify world metadata files (for CI without a running Gazebo container).",
    )
    args = parser.parse_args()

    started = time.monotonic()
    world_result = verify_world_metadata()

    if args.check_only_world:
        summary: dict[str, Any] = {
            "passed": world_result["passed"],
            "mode": "check_only_world",
            "checked_at": _utc_now(),
            "elapsed_s": round(time.monotonic() - started, 3),
            "world_metadata": world_result,
        }
        if args.out is not None:
            merge_eval_output(Path(args.out), "gazebo_6room_live", summary)
        if summary["passed"]:
            print(
                f"SIM_6ROOM_WORLD_OK rooms={world_result['rooms_count']} "
                f"avatars={world_result['human_avatars_count']} "
                f"doors={world_result['articulated_doors_count']}/{world_result['articulated_joints_count']}joints"
            )
            return 0
        print("SIM_6ROOM_WORLD_FAILED:", json.dumps(world_result["errors"], ensure_ascii=False), file=sys.stderr)
        return 1

    out_path = Path(args.out) if args.out is not None else DEFAULT_OUT

    container_result = check_container_health(args.container)
    topic_graph_result = check_ros_topic_graph(args.container) if container_result["passed"] else {"passed": False, "skipped": True}

    if container_result["passed"]:
        live_streams_result, npz_bytes = probe_live_ros_streams(args.container, args.timeout)
    else:
        live_streams_result, npz_bytes = {"passed": False, "skipped": True}, None

    if npz_bytes is not None:
        vision_result = run_door_vision_detector_readonly(args.vision_image, npz_bytes)
    else:
        vision_result = {"passed": False, "skipped": True, "error": "No live RGB-D frame captured"}

    all_passed = all(
        [
            world_result["passed"],
            container_result["passed"],
            topic_graph_result["passed"],
            live_streams_result["passed"],
            vision_result["passed"],
        ]
    )

    summary = {
        "passed": all_passed,
        "mode": "live_gazebo",
        "checked_at": _utc_now(),
        "elapsed_s": round(time.monotonic() - started, 3),
        "world_metadata": world_result,
        "container_health": container_result,
        "ros_topic_graph": topic_graph_result,
        "live_streams": live_streams_result,
        "door_vision_detector": vision_result,
    }
    merge_eval_output(out_path, "gazebo_6room_live", summary)

    if all_passed:
        doors_info = live_streams_result["articulated_doors"]
        print(
            f"SIM_6ROOM_LIVE_OK rooms={world_result['rooms_count']} "
            f"doors={doors_info['verified_doors_count']}/{doors_info['expected_doors_count']} "
            f"joints={doors_info['verified_joints_count']}/{doors_info['expected_joints_count']} "
            f"clock_dt={live_streams_result['clock']['dt_s']}s "
            f"rgb_var={live_streams_result['camera_rgb']['variance']} "
            f"depth_valid={live_streams_result['camera_depth']['valid_finite_ratio']} "
            f"vision_ms={vision_result['inference_ms']}"
        )
        return 0

    print("SIM_6ROOM_LIVE_FAILED", file=sys.stderr)
    for name, block in (
        ("world_metadata", world_result),
        ("container_health", container_result),
        ("ros_topic_graph", topic_graph_result),
        ("live_streams", live_streams_result),
        ("door_vision_detector", vision_result),
    ):
        if not block.get("passed"):
            print(f"  - {name}: {json.dumps(block, ensure_ascii=False)[:600]}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
