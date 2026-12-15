import json
import stat
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from observe_navigation import capture, local_url


class Handler(BaseHTTPRequestHandler):
    requests = []

    def do_GET(self):
        self.requests.append((self.command, self.path))
        responses = {
            "/api/state": {"status": "online", "x": 1.2, "stop_latched": True,
                           "chat_history": ["PRIVATE_CHAT_MARKER"], "people": ["PRIVATE_PERSON_MARKER"],
                           "safety_reason": "Parada travada"},
            "/api/navigation": {"status": "navigating", "active": True,
                                "goal": {"x": 2.0, "y": 1.0}, "detail": "PRIVATE_DETAIL_MARKER",
                                "grid": {"version": 120, "known_cells": 15865},
                                "feedback": {"recoveries": 2, "heading_error_rad": 0.3},
                                "events": [{"event": "EVENT_NAVIGATION_RESULT", "ros_status": 6,
                                            "error_code": 106, "error_msg": "PRIVATE_ERROR_MARKER"},
                                           {"event": "EVENT_DOOR_CLEARANCE_BLOCKED", "stage": "alignment",
                                            "portal_id": "portal-1", "unknown_lanes": 3, "grid_version": 120,
                                            "geometry": "PRIVATE_MAP_MARKER"}]},
            "/api/perception/detections": {"ready": True, "age_s": 0.3,
                                          "doors": [{"id": "portal-1", "width_m": 1.2, "bbox": [0.1, 0.2, 0.4, 0.8],
                                                     "leaf_state": "unknown", "jpeg": "PRIVATE_IMAGE_MARKER"}]},
            "/api/mapping/graph.json": {"frame_id": "map", "sensor_age_s": .2, "version": 4,
                "persistence": {"map_id": "map-1", "localization": "current_session"},
                "semantic_memory": {"map_id": "map-1", "active_region": "region-1", "last_visit_pose": [0., 0., 0.],
                    "portals": [{"id": "portal-1", "frame_id": "map", "x": 2., "y": 0., "yaw": 0.,
                                 "width_m": 1.2, "state": "unknown", "summary": "PRIVATE_ROOM_DESCRIPTION"}],
                    "crossing_events": [{"event_id": "event-1", "event": "EVENT_ROOM_TRANSITION",
                        "portal_id": "portal-1", "from_region_id": "region-1", "target_region_id": "region-2",
                        "stamp_s": 11., "description": "PRIVATE_TRANSITION"}],
                    "keyframes": [{"description": "PRIVATE_KEYFRAME"}]}, "points": ["PRIVATE_POINTS"]},
        }
        body = json.dumps(responses[self.path]).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


class CaptureTest(unittest.TestCase):
    def test_opt_in_map_trace_captures_portal_identity_and_crossing_without_private_data(self):
        Handler.requests = []
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                output = Path(tmp) / "map-trace.jsonl"
                capture(f"http://127.0.0.1:{server.server_port}", output, .25, .2, .5, mapping_interval=1.)
                contents = output.read_text()
                self.assertNotIn('PRIVATE_', contents)
                samples = [json.loads(line)['samples'] for line in contents.splitlines()]
                maps = [s['/api/mapping/graph.json']['data'] for s in samples if '/api/mapping/graph.json' in s]
                self.assertEqual(len(maps), 1)
                self.assertEqual(maps[0]['persistence']['map_id'], 'map-1')
                memory = maps[0]['semantic_memory']
                self.assertEqual(memory['last_visit_pose'], [0., 0., 0.])
                self.assertEqual(memory['portals'][0]['id'], 'portal-1')
                self.assertEqual(memory['crossing_events'][0]['target_region_id'], 'region-2')
                self.assertEqual(stat.S_IMODE(output.stat().st_mode), 0o600)
        finally:
            server.shutdown()
            server.server_close()
            thread.join()

    def test_local_get_trace_excludes_private_fields_and_preserves_door_state(self):
        Handler.requests = []
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                output = Path(tmp) / "trace.jsonl"
                capture(f"http://127.0.0.1:{server.server_port}", output, 0.25, 0.2, 0.5)
                contents = output.read_text()
                self.assertNotIn("PRIVATE_", contents)
                lines = [json.loads(line) for line in contents.splitlines()]
                self.assertGreaterEqual(len(lines), 1)
                sample = lines[0]["samples"]
                self.assertEqual(sample["/api/state"]["data"]["safety_reason_code"], "stop_latched")
                door = sample["/api/perception/detections"]["data"]["doors"][0]
                self.assertEqual(door, {"id": "portal-1", "leaf_state": "unknown", "width_m": 1.2,
                                        "bbox": [0.1, 0.2, 0.4, 0.8]})
                self.assertEqual(sample["/api/navigation"]["data"]["goal"]["x"], 2.0)
                nav = sample["/api/navigation"]["data"]
                self.assertEqual(nav["grid"]["version"], 120)
                self.assertEqual(nav["feedback"]["recoveries"], 2)
                self.assertEqual(nav["events"][0]["error_code"], 106)
                self.assertEqual(nav["events"][1], {"event": "EVENT_DOOR_CLEARANCE_BLOCKED", "stage": "alignment",
                                 "portal_id": "portal-1", "unknown_lanes": 3, "grid_version": 120})
                self.assertEqual(stat.S_IMODE(output.stat().st_mode), 0o600)
                self.assertEqual({request[0] for request in Handler.requests}, {"GET"})
                self.assertEqual({request[1] for request in Handler.requests},
                                 {"/api/state", "/api/navigation", "/api/perception/detections"})
                with self.assertRaises(FileExistsError):
                    capture(f"http://127.0.0.1:{server.server_port}", output, 0.25, 0.2, 0.5)
        finally:
            server.shutdown()
            server.server_close()
            thread.join()

    def test_rejects_remote_urls_credentials_and_extra_paths(self):
        for value in ("http://example.org:8000", "http://user:secret@127.0.0.1:8000",
                      "http://127.0.0.1:8000/private", "http://127.0.0.1:8000/?secret=1"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                local_url(value)

    def test_unavailable_gateway_is_recorded_without_exception_or_raw_error(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        port = server.server_port
        server.server_close()
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "offline.jsonl"
            capture(f"http://127.0.0.1:{port}", output, 0.21, 0.2, 0.1)
            for sample in json.loads(output.read_text().splitlines()[0])["samples"].values():
                self.assertEqual(sample["error"], "unavailable")


if __name__ == "__main__":
    unittest.main()
