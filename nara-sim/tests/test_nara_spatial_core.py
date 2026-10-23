"""Testes do planejador sem dependências ROS/Ollama."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/smartwheelchair/scripts"))

from nara_spatial_core import AccessibilityPolicy, MAP_FRAME, choose_accessible_goal


def node(node_id, labels, x):
    return {
        "id": node_id, "kind": "room", "labels": labels, "description": node_id,
        "pose": {"x": x, "y": 0.0, "z": 1.0, "frame_id": MAP_FRAME},
        "approach_pose": {"x": x, "y": 0.0, "yaw": 0.0, "frame_id": MAP_FRAME},
        "confidence": 0.95, "image_ref": "frame:1", "observed_at": 1.0,
        "verified": True, "source": "rgbd+tf+costmap",
    }


def edge(source, target, length, **changes):
    result = {
        "source": source, "target": target, "length_m": length,
        "min_width_m": 1.2, "max_slope_deg": 2.0,
        "has_steps": False, "verified": True, "blocked": False,
        "observed_at": 1.0, "source_evidence": "costmap",
    }
    result.update(changes)
    return result


class SpatialPlannerTest(unittest.TestCase):
    def setUp(self):
        self.state = {
            "start_node_id": "hall",
            "intent_tags": ["artefatos_espaciais"],
            "min_width_m": 0.90,
            "nodes": {
                "hall": node("hall", ["entrada"], 0.0),
                "space": node("space", ["artefatos_espaciais"], 3.0),
                "space_far": node("space_far", ["artefatos_espaciais"], 8.0),
            },
            "edges": [edge("hall", "space", 3.0), edge("hall", "space_far", 8.0)],
        }

    def test_selects_nearest_verified_accessible_destination(self):
        result = choose_accessible_goal(self.state, AccessibilityPolicy())
        self.assertEqual(result.node_id, "space")
        self.assertEqual(result.node_ids, ["hall", "space"])
        self.assertEqual(result.goal_pose["frame_id"], MAP_FRAME)

    def test_rejects_steps_narrow_unknown_and_unverified_routes(self):
        for invalid in (
            {"has_steps": True}, {"min_width_m": 0.60},
            {"verified": False}, {"blocked": True},
            {"max_slope_deg": 12.0},
        ):
            with self.subTest(invalid=invalid):
                self.state["edges"] = [edge("hall", "space", 3.0, **invalid)]
                self.assertIsNone(choose_accessible_goal(self.state, AccessibilityPolicy()))

    def test_rejects_low_confidence_and_wrong_frame(self):
        self.state["edges"] = [edge("hall", "space", 3.0)]
        self.state["nodes"]["space"]["confidence"] = 0.4
        self.assertIsNone(choose_accessible_goal(self.state, AccessibilityPolicy()))
        self.state["nodes"]["space"]["confidence"] = 0.95
        self.state["nodes"]["space"]["approach_pose"]["frame_id"] = "odom"
        self.assertIsNone(choose_accessible_goal(self.state, AccessibilityPolicy()))


if __name__ == "__main__":
    unittest.main()
