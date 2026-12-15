#!/usr/bin/env python3
"""Capture a bounded, read-only local trace of navigation and door perception.

The gateway responses may include sensitive content. Only the explicit fields
below are written: never persist chat, image bytes, HTTP headers or raw errors.
"""
import argparse
import ipaddress
import json
import math
import os
import re
import time
from datetime import datetime, timezone
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

ENDPOINTS = ("/api/state", "/api/navigation", "/api/perception/detections")
MAP_ENDPOINT = "/api/mapping/graph.json"
MAX_BODY = 1024 * 1024
SAFE_ID = re.compile(r"^[A-Za-z0-9_./:-]{1,96}$")


def fields(obj, names):
    """Select scalar or nested allowlisted diagnostic values, never free text."""
    if not isinstance(obj, dict):
        return {}
    result = {}
    for key, kind in names.items():
        value = obj.get(key)
        if isinstance(kind, dict):
            if isinstance(value, dict):
                result[key] = fields(value, kind)
        elif kind == "number" and isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
            result[key] = value
        elif kind == "bool" and isinstance(value, bool):
            result[key] = value
        elif kind == "id" and isinstance(value, str) and SAFE_ID.fullmatch(value):
            result[key] = value
    return result


POSE = {"x": "number", "y": "number", "yaw": "number"}
STATE_FIELDS = {
    "status": "id", "motion_epoch": "number", "stop_latched": "bool",
    "is_exploring": "bool", **POSE,
    "safety_bridge": {"status": "id", "age_s": "number", "epoch": "number", "enabled": "bool"},
    "safety_scan_ages_s": {"front": "number", "left": "number", "right": "number", "rear": "number"},
    "laser": {"front": "number", "left": "number", "right": "number"},
    "motion": {"status": "id", "requested_m": "number", "traveled_m": "number"},
    "route_mission": {"status": "id", "stage": "id", "target_id": "id", "observed": "number", "progress_m": "number"},
}
NAV_FIELDS = {
    "status": "id", "active": "bool", "token": "number", "stop_latched": "bool",
    "requires_stop": "bool", "server_ready": "bool", "goal": {**POSE, "frame_id": "id"},
    "feedback": {"distance_remaining": "number", "recoveries": "number", "heading_error_rad": "number"},
    "grid": {"frame_id": "id", "width": "number", "height": "number", "resolution": "number",
             "version": "number", "known_cells": "number"},
}
DOOR_FIELDS = {
    "id": "id", "frame_id": "id", "component": "id", "state": "id", "leaf_state": "id",
    "frame_geometry_status": "id", "geometry_status": "id", "source": "id", "width_basis": "id",
    "width_m": "number", "frame_span_m": "number", "distance_m": "number", "bearing": "number", "bearing_rad": "number",
    "x": "number", "y": "number", "yaw": "number", "confidence": "number",
}
SAFETY_REASONS = {
    "Parada inicial": "initial_stop",
    "Parada travada": "stop_latched",
    "Sensor/TF de segurança ausente ou desatualizado": "sensor_or_tf_stale",
    "Trajeto bloqueado: tente ré reta lenta se a traseira estiver livre": "path_blocked",
    "Ré reta limitada a 0,08 m/s para afastar do obstáculo frontal": "slow_reverse",
    "Comando autorizado pelos sensores": "sensor_approved",
    "Controle liberado; sensores serão reavaliados a cada comando": "control_enabled",
}


def sanitize(endpoint, data):
    if endpoint == ENDPOINTS[0]:
        result = fields(data, STATE_FIELDS)
        reason = data.get("safety_reason") if isinstance(data, dict) else None
        if isinstance(reason, str) and reason in SAFETY_REASONS:
            result["safety_reason_code"] = SAFETY_REASONS[reason]
        return result
    if endpoint == ENDPOINTS[1]:
        result = fields(data, NAV_FIELDS)
        if isinstance(data, dict) and isinstance(data.get("events"), list):
            event_fields = {"event": "id", "token": "number", "status": "id", "ros_status": "number", "error_code": "number",
                            **POSE, "distance_remaining_m": "number",
                            "stage": "id", "portal_id": "id", "grid_version": "number", "candidate_lanes": "number",
                            "join_blocked_lanes": "number", "unknown_lanes": "number",
                            "occupied_lanes": "number", "outside_map_lanes": "number",
                            "candidate_poses": "number", "unknown_poses": "number",
                            "occupied_poses": "number", "outside_map_poses": "number"}
            result["events"] = [fields(event, event_fields) for event in data["events"][-30:] if isinstance(event, dict)]
        return result
    if endpoint == MAP_ENDPOINT:
        result = fields(data, {"frame_id": "id", "sensor_age_s": "number", "version": "number",
                               "persistence": {"map_id": "id", "localization": "id"}})
        memory = data.get("semantic_memory") if isinstance(data, dict) else None
        if isinstance(memory, dict):
            clean = fields(memory, {"map_id": "id", "active_region": "id", "last_visit_stamp": "number"})
            pose = memory.get("last_visit_pose")
            if (isinstance(pose, list) and len(pose) == 3 and
                    all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in pose)):
                clean["last_visit_pose"] = pose
            if isinstance(memory.get("portals"), list):
                clean["portals"] = [fields(item, DOOR_FIELDS) for item in memory["portals"][-100:] if isinstance(item, dict)]
            if isinstance(memory.get("crossing_events"), list):
                event_fields = {"event_id": "id", "event": "id", "portal_id": "id", "frame_id": "id",
                                "from_region_id": "id", "target_region_id": "id", "source": "id",
                                "stamp_s": "number", "direction": "number", "x": "number", "y": "number"}
                clean["crossing_events"] = [fields(item, event_fields) for item in memory["crossing_events"][-100:] if isinstance(item, dict)]
            result["semantic_memory"] = clean
        return result
    result = fields(data, {"ready": "bool", "age_s": "number", "overlay_valid": "bool", "stamp_s": "number"})
    if isinstance(data, dict):
        for key in ("doors", "door_candidates"):
            value = data.get(key)
            if isinstance(value, list):
                doors = []
                for item in value[:100]:
                    if not isinstance(item, dict):
                        continue
                    door = fields(item, DOOR_FIELDS)
                    for box_key in ("bbox", "frame_bbox"):
                        box = item.get(box_key)
                        if (isinstance(box, list) and len(box) == 4 and
                                all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in box)):
                            door[box_key] = box
                    doors.append(door)
                result[key] = doors
    return result


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def local_url(url):
    parsed = urlsplit(url)
    if parsed.scheme != "http" or parsed.username or parsed.password or parsed.path not in ("", "/") or parsed.query or parsed.fragment:
        raise ValueError("Use uma URL HTTP local sem caminho nem credenciais")
    try:
        host_ok = parsed.hostname == "localhost" or ipaddress.ip_address(parsed.hostname or "").is_loopback
        port = parsed.port
    except ValueError:
        host_ok, port = False, None
    if not host_ok or not port:
        raise ValueError("Use localhost ou IP loopback e informe a porta")
    return url.rstrip("/")


def fetch(opener, base, endpoint, timeout):
    start = time.monotonic()
    try:
        with opener.open(Request(base + endpoint, headers={"Accept": "application/json"}), timeout=timeout) as response:
            raw = response.read(MAX_BODY + 1)
            if len(raw) > MAX_BODY:
                raise ValueError("too_large")
        data = json.loads(raw)
        result = {"ok": True, "data": sanitize(endpoint, data)}
    except HTTPError as exc:
        result = {"ok": False, "error": "http", "status": exc.code}
    except (URLError, TimeoutError, OSError):
        result = {"ok": False, "error": "unavailable"}
    except (ValueError, TypeError):
        result = {"ok": False, "error": "invalid_response"}
    result["duration_s"] = round(time.monotonic() - start, 3)
    return result


def capture(base, path, duration, interval, timeout, mapping_interval=None):
    base = local_url(base)
    if not (0 < duration <= 3600 and 0.2 <= interval <= 60 and 0 < timeout <= 5):
        raise ValueError("Duração, intervalo ou timeout fora dos limites")
    if mapping_interval is not None and not 1 <= mapping_interval <= 60:
        raise ValueError("Intervalo do mapa deve estar entre 1 e 60 segundos")
    opener = build_opener(ProxyHandler({}), NoRedirect())
    start = time.monotonic()
    next_mapping = start
    # O_EXCL avoids overwriting a previous operator trace; 0600 protects poses.
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as out:
        try:
            while True:
                elapsed = time.monotonic() - start
                if elapsed >= duration:
                    break
                record = {"time_utc": datetime.now(timezone.utc).isoformat(), "elapsed_s": round(elapsed, 3),
                          "samples": {endpoint: fetch(opener, base, endpoint, timeout) for endpoint in ENDPOINTS}}
                if mapping_interval is not None and time.monotonic() >= next_mapping:
                    record["samples"][MAP_ENDPOINT] = fetch(opener, base, MAP_ENDPOINT, timeout)
                    next_mapping = time.monotonic() + mapping_interval
                out.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                out.flush()
                delay = min(interval, duration - (time.monotonic() - start))
                if delay > 0:
                    time.sleep(delay)
        except KeyboardInterrupt:
            pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", help="Novo arquivo JSONL; não sobrescreve")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--duration", type=float, default=60)
    parser.add_argument("--interval", type=float, default=0.5)
    parser.add_argument("--timeout", type=float, default=1)
    parser.add_argument("--mapping-interval", type=float, help="Ativa amostragem do mapa a cada 1 a 60 segundos")
    args = parser.parse_args()
    capture(args.url, args.output, args.duration, args.interval, args.timeout, args.mapping_interval)


if __name__ == "__main__":
    main()
