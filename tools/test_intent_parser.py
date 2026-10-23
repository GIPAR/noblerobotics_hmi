"""Phase 1 contracts: typed actions, fast safety classification and model failures.

Run with: python3 -m unittest discover -s tools -p test_intent_parser.py -v
These unit tests never contact Ollama, ROS or any actuator.
"""
import json
from pathlib import Path
import statistics
import sys
import time
import unittest
from unittest.mock import Mock, patch

import requests
from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.agent.intent import parse_robot_intent
from backend.agent.state import RobotAction


ACCEPTANCE_CASES = [
    ("pare a cadeira", "stop", None),
    ("frear", "stop", None),
    ("socorro", "stop", None),
    ("ande 2 metros", "forward", 2.0),
    ("avance 1,5 m", "forward", 1.5),
    ("recue 50 cm", "backward", 0.5),
    ("vire à esquerda", "turn_left", None),
    ("descreva o que a câmera vê", "describe_scene", None),
    ("explore o laboratório", "explore", None),
    ("quais objetos já foram mapeados?", "query_map", None),
]


def response(content, **envelope):
    reply = Mock()
    reply.json.return_value = {"message": {"content": content}, **envelope}
    return reply


class IntentParserTests(unittest.TestCase):
    def assert_typed(self, parsed):
        self.assertIsInstance(parsed.action, RobotAction)
        validated = RobotAction.model_validate(parsed.action.model_dump())
        self.assertEqual(validated, parsed.action)
        return validated

    def test_ten_portuguese_commands_are_typed_and_classified(self):
        for text, action, distance in ACCEPTANCE_CASES:
            with self.subTest(command=text), patch("backend.agent.intent.requests.post") as post:
                post.return_value = response(json.dumps({
                    "action_type": action, "distance_m": distance,
                    "explanation": "Habilidade solicitada, ainda não executada.",
                }))
                parsed = parse_robot_intent(text)
                plan = self.assert_typed(parsed)
                self.assertFalse(parsed.error)
                self.assertEqual(plan.action_type, action)
                self.assertEqual(plan.distance_m, distance)
                if action in {"stop", "forward", "backward"}:
                    post.assert_not_called()
                    self.assertEqual(parsed.source, "deterministic")
                else:
                    self.assertEqual(parsed.source, "ollama")
                    self.assertEqual(post.call_args.kwargs["json"]["format"], RobotAction.model_json_schema())

    def test_stop_fast_path_does_not_wait_for_inference(self):
        elapsed = []
        with patch("backend.agent.intent.requests.post", side_effect=AssertionError("Ollama must not be called")):
            for _ in range(100):
                for text in ["pare", "frear", "socorro", "PARE A CADEIRA!", "parada de emergência"]:
                    started = time.perf_counter()
                    parsed = parse_robot_intent(text)
                    elapsed.append((time.perf_counter() - started) * 1000)
                    self.assertEqual(parsed.action.action_type, "stop")
        p95 = sorted(elapsed)[int(len(elapsed) * .95)]
        self.assertLess(p95, 50, "Stop classification p95 must be below 50 ms (not physical braking time)")
        print(f"\nStop fast path: {len(elapsed)} samples, median={statistics.median(elapsed):.3f} ms, p95={p95:.3f} ms")

    def test_metric_distances_and_directions_are_not_generated(self):
        cases = [("NARA, por favor ande dois metros", "forward", 2.0),
                 ("ande 10 metros para frente", "forward", 10.0),
                 ("mova-se 50 cm para trás", "backward", .5),
                 ("ande .5 m", "forward", .5),
                 ("recue 4m", "backward", 4.0),
                 ("ande para frente", "forward", 1.0)]
        with patch("backend.agent.intent.requests.post", side_effect=AssertionError("Unexpected inference")):
            for text, action, distance in cases:
                with self.subTest(command=text):
                    parsed = parse_robot_intent(text)
                    self.assertFalse(parsed.error)
                    self.assertEqual((parsed.action.action_type, parsed.action.distance_m), (action, distance))

    def test_invalid_or_composite_linear_commands_are_typed_refusals(self):
        with patch("backend.agent.intent.requests.post", side_effect=AssertionError("Unexpected inference")):
            for text in ["ande 0 metros", "ande -2 metros", "ande 40 metros", "ande onze metros",
                         "ande 2", "ande 5 segundos", "ande 2 km", "ande 2 metros e volte 1 metro",
                         "ande 2 metros depois vire à esquerda", "ande 2 metros para direita",
                         "ande 2 metros para frente para trás"]:
                with self.subTest(command=text):
                    parsed = parse_robot_intent(text)
                    self.assert_typed(parsed)
                    self.assertEqual(parsed.action.action_type, "chat")
                    self.assertTrue(parsed.error)
                    self.assertIsNone(parsed.action.distance_m)

    def test_word_boundaries_do_not_turn_wall_into_stop(self):
        with patch("backend.agent.intent.requests.post", return_value=response(json.dumps({
            "action_type": "describe_scene", "explanation": "Descrever a cena."
        }))) as post:
            parsed = parse_robot_intent("A parede está cinza, descreva a cena")
            self.assertEqual(parsed.action.action_type, "describe_scene")
            post.assert_called_once()

    def test_ollama_receives_schema_and_configured_local_model(self):
        with patch("backend.agent.intent.requests.post", return_value=response(json.dumps({
            "action_type": "chat", "explanation": "Responder à pergunta."
        }))) as post:
            parsed = parse_robot_intent("Olá, como vai?", model="qwen2.5:3b", base_url="http://127.0.0.1:11434/")
            self.assertFalse(parsed.error)
            args, kwargs = post.call_args
            self.assertEqual(args[0], "http://127.0.0.1:11434/api/chat")
            payload = kwargs["json"]
            self.assertEqual(payload["model"], "qwen2.5:3b")
            self.assertEqual(payload["format"], RobotAction.model_json_schema())
            self.assertIsInstance(payload["format"], dict)
            self.assertFalse(payload["stream"])
            self.assertEqual(payload["options"]["temperature"], 0)
            self.assertGreater(kwargs["timeout"][1], 0)

    def test_json_schema_and_transport_failures_never_escape_as_json_errors(self):
        invalid = ["", "not JSON", "```json\n{}\n```", "{}", "[]", "null",
                   '{"action_type":"fly","explanation":"Voar"}',
                   '{"action_type":"chat","explanation":" "}',
                   '{"action_type":"chat","explanation":"x","linear_x":1}',
                   '{"action_type":"turn_left","explanation":"x","duration":99}',
                   '{"action_type":"forward","explanation":"x"}',
                   '{"action_type":"forward","explanation":"x","distance_m":"2"}',
                   '{"action_type":"forward","explanation":"x","distance_m":NaN}']
        for content in invalid:
            with self.subTest(content=content), patch("backend.agent.intent.requests.post", return_value=response(content)):
                parsed = parse_robot_intent("interprete esta solicitação")
                self.assert_typed(parsed)
                self.assertEqual(parsed.action.action_type, "chat")
                self.assertTrue(parsed.error)
        for error in [requests.Timeout(), requests.ConnectionError(), requests.HTTPError()]:
            with self.subTest(error=type(error).__name__), patch("backend.agent.intent.requests.post", side_effect=error):
                parsed = parse_robot_intent("Olá")
                self.assert_typed(parsed)
                self.assertTrue(parsed.error)

    def test_invalid_or_truncated_envelopes_are_typed_refusals(self):
        for payload in [{}, [], {"message": None}, {"message": {"content": {}}},
                        {"done": False, "message": {"content": '{"action_type":"chat","explanation":"x"}'}},
                        {"done_reason": "length", "message": {"content": '{"action_type":"chat","explanation":"x"}'}}]:
            with self.subTest(payload=payload), patch("backend.agent.intent.requests.post") as post:
                post.return_value.json.return_value = payload
                parsed = parse_robot_intent("Olá")
                self.assert_typed(parsed)
                self.assertTrue(parsed.error)

    def test_generated_linear_distance_is_replaced_with_user_measurement(self):
        with patch("backend.agent.intent.requests.post", return_value=response(json.dumps({
            "action_type": "forward", "distance_m": 1.0, "explanation": "Andar um metro."
        }))):
            parsed = parse_robot_intent("Você poderia avançar cinco metros?")
            self.assertEqual(parsed.action.distance_m, 5.0)
            self.assertNotIn("um metro", parsed.action.explanation)
            negated = parse_robot_intent("Não ande 2 metros")
            self.assert_typed(negated)
            self.assertTrue(negated.error)
            self.assertEqual(negated.action.action_type, "chat")
            backward = parse_robot_intent("Você poderia recuar dois metros?")
            self.assertEqual(backward.action.action_type, "backward")
            self.assertEqual(backward.action.distance_m, 2.0)
            unrequested = parse_robot_intent("Quais sensores você tem?")
            self.assertTrue(unrequested.error)
            self.assertEqual(unrequested.action.action_type, "chat")

    def test_empty_input_is_typed_and_does_not_contact_model(self):
        with patch("backend.agent.intent.requests.post", side_effect=AssertionError("Unexpected inference")):
            for value in ["", "  ", None, 123]:
                with self.subTest(value=value):
                    parsed = parse_robot_intent(value)
                    self.assert_typed(parsed)
                    self.assertTrue(parsed.error)

    def test_model_rejects_invalid_physical_parameters(self):
        for fields in [dict(action_type="forward"), dict(action_type="forward", distance_m=0),
                       dict(action_type="backward", distance_m=11),
                       dict(action_type="forward", distance_m=True),
                       dict(action_type="stop", distance_m=2),
                       dict(action_type="forward", distance_m=float("inf"))]:
            with self.subTest(fields=fields), self.assertRaises(ValidationError):
                RobotAction(explanation="Solicitação de teste", **fields)


if __name__ == "__main__":
    unittest.main()
