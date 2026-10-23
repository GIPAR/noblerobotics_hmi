"""Exercise the real LangGraph node with mocked transport and robot adapter."""
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "nara-sim/src/smartwheelchair/scripts"))
from backend.agent.graph import NaraAgentSystem
from backend.agent.state import RobotAction


class IntentGraphTests(unittest.TestCase):
    def agent(self):
        agent = NaraAgentSystem.__new__(NaraAgentSystem)
        agent.text_model_name = "qwen2.5:3b"
        agent.ollama_base_url = "http://localhost:11434"
        agent.ros_node = SimpleNamespace(last_decision={}, execute_motion=Mock(), stop_robot=Mock())
        agent.llm = Mock()
        return agent

    def test_stop_node_is_typed_without_contacting_model_or_actuator(self):
        agent = self.agent()
        with patch("backend.agent.intent.requests.post", side_effect=AssertionError("Unexpected inference")):
            result = agent.node_parse_intent({"user_input": "pare a cadeira"})
        self.assertIsInstance(result["action_plan"], RobotAction)
        self.assertEqual(result["action_plan"].action_type, "stop")
        self.assertEqual(result["intent_source"], "deterministic")
        self.assertEqual(agent.ros_node.last_decision["action_type"], "stop")
        agent.ros_node.stop_robot.assert_not_called()
        agent.ros_node.execute_motion.assert_not_called()

    def test_two_metre_node_ignores_llm_duration(self):
        agent = self.agent()
        with patch("backend.agent.intent.requests.post", side_effect=AssertionError("Unexpected inference")):
            result = agent.node_parse_intent({"user_input": "ande 2 metros"})
        self.assertEqual(result["action_plan"].distance_m, 2.0)
        self.assertFalse(result["intent_error"])
        agent.ros_node.execute_motion.assert_not_called()

    def test_rejected_parse_routes_to_response_without_motion_or_retry(self):
        agent = self.agent()
        agent.graph = agent._build_graph()
        reply = Mock()
        reply.json.return_value = {"message": {"content": "invalid JSON"}}
        with patch("backend.agent.intent.requests.post", return_value=reply) as post:
            final = agent.graph.invoke({"user_input": "interprete a solicitação"})
        self.assertIsInstance(final["action_plan"], RobotAction)
        self.assertEqual(final["action_plan"].action_type, "chat")
        self.assertTrue(final["intent_error"])
        self.assertEqual(final["final_reply"], final["intent_error"])
        agent.llm.invoke.assert_not_called()
        agent.ros_node.execute_motion.assert_not_called()
        agent.ros_node.stop_robot.assert_not_called()
        post.assert_called_once()


if __name__ == "__main__":
    unittest.main()
