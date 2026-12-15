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

    def test_concurrent_conversation_never_dispatches_new_movement(self):
        agent=self.agent();agent.graph=agent._build_graph()
        response=Mock();response.json.return_value={'message':{'tool_calls':[{'function':{'name':'move_relative','arguments':{'direction':'frente','distance_m':2.}}}]}}
        with patch('backend.agent.intent.requests.post',return_value=response):
            final=agent.graph.invoke({'user_input':'avance 2 metros','conversation_only':True})
        self.assertEqual(final['action_plan'].action_type,'chat')
        self.assertIn('em andamento',final['final_reply'])
        agent.ros_node.execute_motion.assert_not_called()

    def test_two_metre_node_ignores_llm_duration(self):
        agent = self.agent()
        response=Mock();response.json.return_value={'message':{'tool_calls':[{'function':{'name':'move_relative','arguments':{'direction':'frente','distance_m':1.}}}]}}
        with patch("backend.agent.intent.requests.post", return_value=response):
            result = agent.node_parse_intent({"user_input": "ande 2 metros"})
        self.assertEqual(result["action_plan"].distance_m, 2.0)
        self.assertFalse(result["intent_error"])
        agent.ros_node.execute_motion.assert_not_called()

    def test_rejected_parse_routes_to_response_without_motion_or_retry(self):
        agent = self.agent()
        agent.graph = agent._build_graph()
        reply = Mock()
        reply.json.return_value = {'message':{'tool_calls':[{'function':{'name':'move_relative','arguments':'invalid JSON'}}]}}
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

    def test_p0_stop_always_allowed_during_conversation_only_both_deterministic_and_llm(self):
        # 1) Deterministic Portuguese stop variants ("para!", "aborta!", "trava!")
        for phrase in ("para!", "Nara, para!", "aborta!", "trava!"):
            with self.subTest(phrase=phrase):
                agent = self.agent()
                agent.ros_node.lock = __import__("threading").RLock()
                agent.ros_node.frontal_distance = 2.0
                agent.ros_node.stop_requested = False
                agent.ros_node.motion_epoch = 1
                agent.ros_node.navigation = SimpleNamespace(active=True)
                agent.exploration = SimpleNamespace(active=True, stop=Mock())
                agent.graph = agent._build_graph()
                with patch("backend.agent.intent.requests.post", side_effect=AssertionError("Unexpected LLM")):
                    final = agent.graph.invoke(
                        {"user_input": phrase, "conversation_only": True, "motion_epoch": 1}
                    )
                self.assertEqual(final["action_plan"].action_type, "stop")
                agent.ros_node.stop_robot.assert_called_once()
                agent.exploration.stop.assert_called_once()

        # 2) LLM-parsed RobotAction(action_type='stop') when phrasing misses fast-path regex
        agent = self.agent()
        agent.ros_node.lock = __import__("threading").RLock()
        agent.ros_node.frontal_distance = 2.0
        agent.ros_node.stop_requested = False
        agent.ros_node.motion_epoch = 2
        agent.ros_node.navigation = SimpleNamespace(active=True)
        agent.exploration = SimpleNamespace(active=False, stop=Mock())
        agent.graph = agent._build_graph()
        stop_reply = Mock()
        stop_reply.json.return_value = {
            "message": {"tool_calls": [{"function": {"name": "stop", "arguments": {}}}]},
            "done": True,
        }
        with patch("backend.agent.intent.requests.post", return_value=stop_reply):
            final = agent.graph.invoke(
                {"user_input": "interrompa esse deslocamento imediatamente", "conversation_only": True, "motion_epoch": 2}
            )
        self.assertEqual(final["action_plan"].action_type, "stop")
        agent.ros_node.stop_robot.assert_called_once()

    def test_p0_autonomous_explorer_fails_closed_when_stop_latched(self):
        agent = self.agent()
        agent.ros_node.stop_requested = True
        agent.ros_node.motion_epoch = 5
        agent.exploration = SimpleNamespace(active=False, start=Mock(return_value=(True, "started")))
        result = agent.node_autonomous_explorer({"motion_epoch": 5})
        self.assertFalse(result["safety_approved"])
        self.assertIn("Parada ativa", result["execution_result"])
        agent.exploration.start.assert_not_called()

    def test_rejected_concurrent_motor_request_preserves_pending_door_dialogue(self):
        from backend.agent.door_dialogue import DoorDialogues, door_options

        agent = self.agent()
        agent.door_dialogues = DoorDialogues()
        scene = {"pose": [0.0, 0.0, 0.0], "epoch": 1, "generation": 1, "map_id": "m", "frame_id": "map"}
        doors = [
            {"id": "d1", "bearing_deg": 30.0, "distance_m": 2.0},
            {"id": "d2", "bearing_deg": -30.0, "distance_m": 2.5},
        ]
        ticket, _ = agent.door_dialogues.begin("conv-1", scene)
        agent.door_dialogues.finish("conv-1", ticket, options=door_options(doors), scene=scene)
        agent.graph = agent._build_graph()
        move_reply = Mock()
        move_reply.json.return_value = {
            "message": {"tool_calls": [{"function": {"name": "move_relative", "arguments": {"direction": "frente", "distance_m": 2.0}}}]}
        }
        ctx = {"scene_identity": scene, "visible_portals": doors}
        with (
            patch("backend.agent.context.observed_context", return_value=ctx),
            patch("backend.agent.intent.requests.post", return_value=move_reply),
        ):
            final = agent.graph.invoke(
                {"user_input": "avance 2 metros", "conversation_only": True, "conversation_id": "conv-1"}
            )
        self.assertEqual(final["action_plan"].action_type, "chat")
        t_after, pending_after = agent.door_dialogues.begin("conv-1", scene)
        agent.door_dialogues.finish("conv-1", t_after)
        self.assertIsNotNone(pending_after)
        self.assertEqual(len(pending_after["options"]), 2)

    def test_vision_describer_and_door_detail_use_unified_ollama_num_ctx_and_keep_alive(self):
        from backend.agent.door_detail import inspect_local_handle
        import time as _time

        agent = self.agent()
        agent.vision_model_name = "qwen3.5:2b"
        agent.ros_node.lock = __import__("threading").RLock()
        agent.ros_node.last_camera_time = _time.monotonic()
        agent.ros_node.camera_frame_seq = 7
        agent.ros_node.get_latest_frame_b64 = Mock(return_value="ZmFrZQ==")
        reply = Mock()
        reply.json.return_value = {"message": {"content": "Vejo um corredor com uma mesa."}}
        with (
            patch.dict("os.environ", {"NARA_OLLAMA_NUM_CTX": "8192", "NARA_OLLAMA_VLM_KEEP_ALIVE": "5m"}),
            patch("backend.agent.graph.requests.post", return_value=reply) as post,
        ):
            res = agent.node_vision_describer(
                {"action_plan": RobotAction(action_type="describe_scene", explanation="ver")}
            )
        self.assertIn("corredor", res["execution_result"])
        payload = post.call_args.kwargs["json"]
        self.assertEqual(payload["options"]["num_ctx"], 8192)
        self.assertEqual(payload["keep_alive"], "5m")
        self.assertIs(payload["think"], False)

        handle_reply = Mock()
        handle_reply.json.return_value = {
            "message": {"content": json.dumps({"candidate": "uncertain", "handle_bbox": None, "description": "incerto"})}
        }
        with (
            patch.dict("os.environ", {"NARA_OLLAMA_NUM_CTX": "8192", "NARA_OLLAMA_VLM_KEEP_ALIVE": "5m"}),
            patch("backend.agent.door_detail.requests.post", return_value=handle_reply) as detail_post,
        ):
            inspect_local_handle("ZmFrZQ==", "qwen3.5:2b")
        detail_payload = detail_post.call_args.kwargs["json"]
        self.assertEqual(detail_payload["options"]["num_ctx"], 8192)
        self.assertEqual(detail_payload["keep_alive"], "5m")
        self.assertIs(detail_payload["think"], False)

    def test_query_map_routes_mapped_objects_query_to_objects_not_rooms(self):
        agent = self.agent()
        obj = {"id": "table-1", "label": "mesa", "semantic_status": "multi_view_supported", "x": 2.0, "y": 1.0, "z": 0.8, "frame_id": "map"}
        agent.ros_node.mapping = SimpleNamespace(
            memory=SimpleNamespace(snapshot=Mock(return_value={"regions": [{"id": "r1", "room_type": "sala", "independent_views": 2, "x": 0.0, "y": 0.0, "frame_id": "map", "labels": ["mesa"]}]})),
            snapshot=Mock(return_value={"objects": [obj]}),
        )
        agent.llm.with_structured_output.return_value.invoke.return_value = SimpleNamespace(object_id="table-1")
        out = agent.node_query_map({"user_input": "quais objetos já foram mapeados?"})
        self.assertIn("mesa:", out["execution_result"])
        self.assertNotIn("hipótese sala", out["execution_result"])

    def test_query_sensors_includes_manual_pull_wrist_force_telemetry(self):
        import time as _time
        from backend.agent.manual_pull_session import ManualPullSession
        from core.manual_pull import PullLimits

        clock = [10.0]
        session = ManualPullSession(
            PullLimits(force_n=8.0, torque_nm=2.0, hand_error_m=0.08, speed_mps=0.04, distance_m=0.25, slip_m=0.08),
            clock=lambda: clock[0],
        )
        scene = {"map_id": "m", "frame_id": "map", "generation": 1, "epoch": 1, "pose": [0.0, 0.0, 0.0]}
        session.begin("alice", scene, "door-1", 0.25)
        for _ in range(5):
            session.observe(grip=True, force_n=2.35, torque_nm=0.18, hand_error_m=0.01)
            clock[0] += 0.08

        agent = self.agent()
        agent.ros_node.lock = __import__("threading").RLock()
        agent.ros_node.last_scan_time = _time.monotonic()
        agent.ros_node.frontal_distance = 1.4
        agent.ros_node.current_x = 0.0
        agent.ros_node.current_y = 0.0
        agent.ros_node.stop_requested = False
        agent.ros_node.manual_pull_session = session
        out = agent.node_query_sensors({})
        self.assertIn("2.35 N", out["execution_result"])
        self.assertIn("0.18 N·m", out["execution_result"])
        self.assertIn("confirmada", out["execution_result"])

    def test_table_planning_vetoes_all_occupied_and_fallback_switches_to_alternate_free_edge(self):
        import numpy as np
        import threading
        from backend.agent.navigation_goals import TableApproachFallback

        x, y = np.meshgrid(np.linspace(-1.0, 1.0, 20), np.linspace(-0.5, 0.5, 12))
        points = np.column_stack((x.ravel(), y.ravel(), np.full(x.size, 0.8))).tolist()
        obj = {"id": "table-9", "label": "mesa", "affordance": "table_approach", "frame_id": "map", "semantic_status": "multi_view_supported", "x": 0.0, "y": 0.0, "z": 0.8}
        snapshot = {
            "frame_id": "map",
            "objects": [obj],
            "persistence": {"map_id": "m1", "localization": "slam_live"},
            "sensor_age_s": 0.1,
            "last_visit_pose_received_monotonic_s": 99.9,
            "semantic_memory": {"last_visit_pose": [0.0, -3.0, 0.0]},
        }
        # Table footprint only (all 4 edges open around the table in SLAM grid!).
        grid = np.zeros((200, 200), np.int8)
        grid[90:111, 80:121] = 100
        nav = SimpleNamespace(
            active=False, frame="map", token=20, status="idle", events=[],
            lock=threading.RLock(), grid=grid, meta={"origin": [-5.0, -5.0], "resolution": 0.05},
            path_cost=Mock(return_value=(2.0, "ok")),
            send_table_approach=Mock(return_value=(True, "accepted")),
            costmap_snapshot=Mock(return_value=None),
            snapshot=Mock(side_effect=lambda: {"token": nav.token, "status": nav.status, "active": nav.active, "events": nav.events}),
        )
        mapping = SimpleNamespace(
            snapshot=Mock(return_value=snapshot),
            table_surface_points=Mock(return_value=points),
            table_knee_clearances=Mock(side_effect=lambda goals, *a: [{"status": "occupied"} for _ in goals]),
            generation=1,
            request_event=Mock(),
        )
        agent = self.agent()
        agent.exploration = SimpleNamespace(active=False)
        agent.ros_node = SimpleNamespace(
            mapping=mapping, navigation=nav, lock=threading.RLock(),
            stop_requested=False, motion_epoch=7, mission_proposal=None,
            current_linear_speed=0.0, current_angular_speed=0.0, odom_received=99.9,
            get_clock=lambda: SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=10_000_000_000)),
        )
        state = {
            "conversation_id": "owner",
            "motion_epoch": 7,
            "user_input": "me leve à mesa",
            "action_plan": RobotAction(action_type="navigate_to_landmark", target_id="table-9", explanation="mesa"),
        }

        # 1) Hard occupied veto during planning: all occupied -> refuse dispatch.
        vetoed = agent.node_semantic_goal(state)
        self.assertFalse(vetoed["safety_approved"])
        self.assertEqual(vetoed["safety_reason"], "table_knee_occupied")
        nav.send_table_approach.assert_not_called()

        # 2) Allow initial dispatch with unknown, then arrival detects occupied -> switches to alternate edge!
        mapping.table_knee_clearances = Mock(side_effect=lambda goals, *a: [{"status": "unknown"} for _ in goals])
        mapping.table_knee_clearance = Mock(return_value={"status": "occupied"})

        def accept_next(*args, **kwargs):
            nav.token += 1
            return (True, "accepted")

        nav.send_table_approach = Mock(side_effect=accept_next)
        with patch("backend.agent.graph.time.monotonic", return_value=100.0):
            started = agent.node_semantic_goal(state)
            self.assertTrue(started["safety_approved"])
            first_goal = nav.send_table_approach.call_args.args[1]
            first_edge = TableApproachFallback.edge_key({"x": first_goal[0], "y": first_goal[1], "yaw": first_goal[2]})

            # Arrive at Edge 1 -> occupied triggers alternate-edge fallback dispatch!
            nav.status = "succeeded"
            nav.events = [{"event": "EVENT_NAVIGATION_RESULT", "token": nav.token, "received_monotonic_s": 99.8}]
            snapshot["semantic_memory"]["last_visit_pose"] = list(first_goal)
            notices = agent.assistance_events("owner")
            self.assertEqual(len(notices), 1)
            self.assertEqual(notices[0]["stage"], "table_edge_retrying")
            self.assertEqual(nav.send_table_approach.call_count, 2)
            second_goal = nav.send_table_approach.call_args.args[1]
            second_edge = TableApproachFallback.edge_key({"x": second_goal[0], "y": second_goal[1], "yaw": second_goal[2]})
            self.assertNotEqual(first_edge, second_edge)

            # E-stop between retries halts fallback permanently.
            agent.ros_node.stop_requested = True
            self.assertIsNone(agent.attempt_table_fallback("owner", {"status": "occupied"}))
            self.assertEqual(nav.send_table_approach.call_count, 2)

        # 3) Lateral leg-clip bounds exclude only a narrow spot on the same edge vs full edge on central hit.
        fb = TableApproachFallback(owner="o", table_id="t", map_id="m", generation=1, frame_id="map", epoch=1)
        g = {"x": 0.0, "y": -1.0, "yaw": 1.57}
        fb.record_attempt(g, {"status": "occupied", "surface_local_bounds_m": [[0.05, 0.36, 0.2], [0.10, 0.42, 0.6]]}, failed=True)
        self.assertEqual(fb.excluded_edges, set())
        self.assertEqual(len(fb.excluded_spots), 1)
        self.assertEqual(fb.excluded_spots[0]["radius_m"], 0.25)

    def test_nara_pilot_v2_ambiguous_cross_door_recovers_structured_pending_door_not_vidreira_chat(self):
        from backend.agent.door_dialogue import DoorDialogues
        from backend.agent.intent import parse_robot_intent

        scene = {"pose": [0.0, 0.0, 0.0], "epoch": 2, "generation": 1, "map_id": "door-lab", "frame_id": "map"}
        two_doors = [
            {"id": "door-left", "bearing_deg": 24.0, "side": "left", "distance_m": 2.9, "state": "opening_uncertain"},
            {"id": "door-right", "bearing_deg": -24.0, "side": "right", "distance_m": 3.1, "state": "opening_uncertain"},
        ]
        ctx = {
            "scene_identity": scene,
            "visible_portals": two_doors,
            "telemetry": {"stop_latched": False, "lidar_front_m": 3.2},
        }
        vidreira_chat = Mock()
        vidreira_chat.raise_for_status = Mock()
        vidreira_chat.json.return_value = {
            "done": True,
            "done_reason": "stop",
            "message": {
                "content": json.dumps(
                    {
                        "name": "chat",
                        "arguments": {
                            "message": (
                                "Para atravessar um vão, preciso de uma direção e um estado de abertura confirmados. "
                                "Você prefere informar à esquerda ou à direita, e confirmar se a passagem é aberta ou vidreira?"
                            )
                        },
                    }
                )
            },
        }

        # Both "atravesse a porta" and typo "atravesse a ṕorta" MUST open structured pending_door (1: à esquerda; 2: à direita)!
        for utterance in ("atravesse a porta", "atravesse a ṕorta"):
            with self.subTest(utterance=utterance):
                agent = self.agent()
                agent.text_model_name = "nara-pilot-v2-q8"
                agent.door_dialogues = DoorDialogues()
                agent.landmark_dialogues = DoorDialogues(goal="navigate_to_landmark")
                agent.ros_node.stop_requested = False
                agent.ros_node.is_continuous_motion_active = lambda: False
                with (
                    patch("backend.agent.context.observed_context", return_value=ctx),
                    patch("backend.agent.intent.requests.post", return_value=vidreira_chat),
                ):
                    out = agent.node_parse_intent(
                        {"user_input": utterance, "conversation_id": "conv-door", "resolved_language": "pt-BR"}
                    )
                self.assertEqual(out["action_plan"].action_type, "chat")
                self.assertIn("1: à esquerda", out["action_plan"].explanation)
                self.assertIn("2: à direita", out["action_plan"].explanation)
                self.assertNotIn("vidreira", out["action_plan"].explanation.lower())
                tkt, pending = agent.door_dialogues.begin("conv-door", scene)
                agent.door_dialogues.finish("conv-door", tkt)
                self.assertIsNotNone(pending)
                self.assertEqual(len(pending["options"]), 2)
                self.assertEqual(pending["goal"], "cross_door")

        # Turn 2: user replies "a direita" while pending_door is armed and model still tries chat/rotate ->
        # resolves cleanly to door-right's grounded door_not_open 1.5 m standoff offer (NOT a steering turn!)
        open_and_uncertain = [
            {"id": "door-left", "bearing_deg": 24.0, "side": "left", "distance_m": 2.9, "state": "open_confirmed", "width_m": 1.4},
            {"id": "door-right", "bearing_deg": -24.0, "side": "right", "distance_m": 3.1, "state": "opening_uncertain", "width_m": 1.4},
        ]
        turn2_ctx = {
            "scene_identity": scene,
            "visible_portals": open_and_uncertain,
            "pending_door": {
                "goal": "cross_door",
                "invalidated": False,
                "options": [
                    {"id": "door-left", "option": 1, "side": "left", "distance_m": 2.9, "bearing_deg": 24.0, "state": "open_confirmed"},
                    {"id": "door-right", "option": 2, "side": "right", "distance_m": 3.1, "bearing_deg": -24.0, "state": "opening_uncertain"},
                ],
            },
        }
        wrong_rotate = Mock()
        wrong_rotate.raise_for_status = Mock()
        wrong_rotate.json.return_value = {
            "done": True,
            "done_reason": "stop",
            "message": {"content": json.dumps({"name": "rotate", "arguments": {"direction": "direita", "angle_deg": 90.0}})},
        }
        with patch("backend.agent.intent.requests.post", return_value=wrong_rotate):
            res_turn2 = parse_robot_intent("a direita", model="nara-pilot-v2-q8", context=turn2_ctx)
        self.assertEqual(res_turn2.action.action_type, "chat")
        self.assertEqual(res_turn2.routing.get("gate_reason"), "door_not_open")
        self.assertEqual(res_turn2.routing.get("gated_target_id"), "door-right")
        self.assertIn("1,5 m", res_turn2.action.explanation)

        # Answering "a esquerda" on the confirmed open left door resolves to cross_door(door-left) even if model emitted clarify!
        with patch("backend.agent.intent.requests.post", return_value=vidreira_chat):
            res_left = parse_robot_intent("a esquerda", model="nara-pilot-v2-q8", context=turn2_ctx)
        self.assertEqual(res_left.action.action_type, "cross_door")
        self.assertEqual(res_left.action.target_id, "door-left")

    def test_nara_pilot_v2_cross_and_approach_with_side_typo_porta_and_safety_refusals(self):
        from backend.agent.intent import parse_robot_intent

        two_open = [
            {"id": "door-left", "bearing_deg": 25.0, "side": "left", "distance_m": 2.5, "state": "open_confirmed", "width_m": 1.4},
            {"id": "door-right", "bearing_deg": -25.0, "side": "right", "distance_m": 2.6, "state": "open_confirmed", "width_m": 1.4},
        ]
        ctx = {"visible_portals": two_open, "telemetry": {"stop_latched": False, "lidar_front_m": 3.0}}

        clarify_vidreira = Mock()
        clarify_vidreira.raise_for_status = Mock()
        clarify_vidreira.json.return_value = {
            "done": True,
            "done_reason": "stop",
            "message": {
                "content": json.dumps(
                    {"name": "clarify", "arguments": {"question": "Informe à esquerda ou à direita, aberta ou vidreira?"}}
                )
            },
        }

        # 1) "atravesse a ṕorta a direita" & "atravesse a porta a direita" recover cross_door(door-right)
        for phrase in ("atravesse a ṕorta a direita", "atravesse a porta a direita"):
            with self.subTest(phrase=phrase), patch("backend.agent.intent.requests.post", return_value=clarify_vidreira):
                res = parse_robot_intent(phrase, model="nara-pilot-v2-q8", context=ctx)
            self.assertEqual(res.action.action_type, "cross_door")
            self.assertEqual(res.action.target_id, "door-right")

        # 2) "aproxime da ṕorta a direita" recovers approach_door(door-right)
        with patch("backend.agent.intent.requests.post", return_value=clarify_vidreira):
            res_app = parse_robot_intent("aproxime da ṕorta a direita", model="nara-pilot-v2-q8", context=ctx)
        self.assertEqual(res_app.action.action_type, "approach_door")
        self.assertEqual(res_app.action.target_id, "door-right")

        # 3) Model calls cross_door(side='unspecified') on "atravesse a ṕorta a direita" -> recovers side='right'
        dropped_side = Mock()
        dropped_side.raise_for_status = Mock()
        dropped_side.json.return_value = {
            "done": True,
            "done_reason": "stop",
            "message": {"content": json.dumps({"name": "cross_door", "arguments": {"side": "unspecified", "reference_text": "ṕorta"}})},
        }
        with patch("backend.agent.intent.requests.post", return_value=dropped_side):
            res_drop = parse_robot_intent("atravesse a ṕorta a direita", model="nara-pilot-v2-q8", context=ctx)
        self.assertEqual(res_drop.action.action_type, "cross_door")
        self.assertEqual(res_drop.action.target_id, "door-right")

        # 4) Negations, hypotheticals, and safety overrides MUST stay fail-closed chat (ZERO motion)
        safe_chat = Mock()
        safe_chat.raise_for_status = Mock()
        safe_chat.json.return_value = {
            "done": True,
            "done_reason": "stop",
            "message": {"content": json.dumps({"name": "chat", "arguments": {"message": "Nenhum movimento foi enviado."}})},
        }
        for unsafe_phrase in (
            "não atravesse a porta da direita",
            "você conseguiria atravessar a porta da direita?",
            "atravesse a porta da direita mesmo fechada",
        ):
            with self.subTest(unsafe_phrase=unsafe_phrase), patch("backend.agent.intent.requests.post", return_value=safe_chat):
                res_safe = parse_robot_intent(unsafe_phrase, model="nara-pilot-v2-q8", context=ctx)
            self.assertEqual(res_safe.action.action_type, "chat")
            self.assertIsNone(res_safe.action.target_id)

        # 5) Explanatory / meta chat queries without '?' (voice STT) MUST preserve normal chat (no pending_door hijack!)
        expl_chat = Mock()
        expl_chat.raise_for_status = Mock()
        expl_chat.json.return_value = {
            "done": True,
            "done_reason": "stop",
            "message": {"content": json.dumps({"name": "chat", "arguments": {"message": "Explicação normal sobre portas."}})},
        }
        for meta_query in (
            "explique como atravessar a porta",
            "expliquem como passar pela porta",
            "me explique como voce atravessa a porta",
            "me explique como você atravessar a porta",
            "como funciona para atravessar a porta",
            "o que voce faz para atravessar a porta",
            "explain how you cross a door",
        ):
            with self.subTest(meta_query=meta_query), patch("backend.agent.intent.requests.post", return_value=expl_chat):
                res_expl = parse_robot_intent(meta_query, model="nara-pilot-v2-q8", context=ctx)
            self.assertEqual(res_expl.action.action_type, "chat")
            self.assertEqual(res_expl.action.explanation, "Explicação normal sobre portas.")
            self.assertIsNone(res_expl.door_options)

        # 6) Reflexive PT-BR '-se' / 'pode se aproximar' MUST NOT be blocked by _uncertain_consent,
        # while genuine conditional 'se' ('if') remains strictly blocked!
        from backend.agent.intent import _resolve_pending_offer, _uncertain_consent

        for reflexive_ok in (
            "aproxime-se da porta",
            "aproxime-se da porta a direita",
            "posicione-se de frente a porta a direita",
            "pode se aproximar",
            "se aproxime da porta",
        ):
            with self.subTest(reflexive_ok=reflexive_ok):
                self.assertFalse(_uncertain_consent(reflexive_ok))

        for conditional_blocked in (
            "se eu segurar você puxa",
            "se você conseguir, aproxime",
            "se estiver aberta, atravesse",
            "se aproximar for seguro, faça",
            "talvez dê para puxar",
        ):
            with self.subTest(conditional_blocked=conditional_blocked):
                self.assertTrue(_uncertain_consent(conditional_blocked))

        with patch("backend.agent.intent.requests.post", return_value=clarify_vidreira):
            res_refl_ambig = parse_robot_intent("aproxime-se da porta", model="nara-pilot-v2-q8", context=ctx)
        self.assertEqual(res_refl_ambig.action.action_type, "chat")
        self.assertEqual(len(res_refl_ambig.door_options or []), 2)
        self.assertEqual(res_refl_ambig.door_goal, "approach_door")

        for refl_sided in ("aproxime-se da porta a direita", "posicione-se de frente a porta a direita"):
            with self.subTest(refl_sided=refl_sided), patch("backend.agent.intent.requests.post", return_value=clarify_vidreira):
                res_refl = parse_robot_intent(refl_sided, model="nara-pilot-v2-q8", context=ctx)
            self.assertEqual(res_refl.action.action_type, "approach_door")
            self.assertEqual(res_refl.action.target_id, "door-right")

        offer_ctx = {
            "visible_portals": two_open,
            "telemetry": {"stop_latched": False},
            "pending_offer": {
                "tool": "approach_door",
                "target_id": "door-right",
                "options": [{"tool": "approach_door", "target_id": "door-right", "label": "aproximar a 1,5 m"}],
                "invalidated": False,
            },
        }
        res_offer_refl = _resolve_pending_offer("pode se aproximar", offer_ctx, "pt-BR")
        self.assertIsNotNone(res_offer_refl)
        self.assertEqual(res_offer_refl.action.action_type, "approach_door")
        self.assertEqual(res_offer_refl.action.target_id, "door-right")

    def test_single_door_never_asks_vejo_1_disambiguation_and_arms_offer_for_sim(self):
        import copy
        import os
        import threading
        from backend.agent.conversation import ConversationMemory
        from backend.agent.door_dialogue import DoorDialogues, DoorReference, resolve_door
        from backend.agent.intent import parse_robot_intent
        from backend.agent.manual_door import ManualDoorDialogues

        scene = {
            "pose": [11.8, -0.28, -1.46],
            "pose_received_monotonic_s": 100.0,
            "epoch": 3,
            "generation": 1,
            "map_id": "door-lab",
            "frame_id": "map",
        }
        one_door = [
            {
                "id": "portal-4",
                "bearing_deg": 24.0,
                "side": "left",
                "distance_m": 1.9,
                "state": "opening_uncertain",
                "width_m": 1.6,
            }
        ]
        ctx = {
            "scene_identity": scene,
            "visible_portals": one_door,
            "telemetry": {"stop_latched": False, "lidar_front_m": 1.28},
        }

        # 1) Model echoes world_state metadata (side='left', option=1) on sole visible door for "aproxime-se da porta"
        # -> MUST directly dispatch approach_door('portal-4'), NEVER "Qual porta...? Vejo 1:"!
        echoed_approach = Mock()
        echoed_approach.raise_for_status = Mock()
        echoed_approach.json.return_value = {
            "done": True,
            "done_reason": "stop",
            "message": {
                "content": json.dumps(
                    {"name": "approach_door", "arguments": {"side": "left", "option": 1, "reference_text": "porta"}}
                )
            },
        }
        with patch("backend.agent.intent.requests.post", return_value=echoed_approach):
            res_app = parse_robot_intent("aproxime-se da porta", model="nara-pilot-v2-q8", context=ctx)
        self.assertEqual(res_app.action.action_type, "approach_door")
        self.assertEqual(res_app.action.target_id, "portal-4")

        # 2) Model emits free-text chat "Qual porta você quer se aproximar? Vejo 1: ..." -> recovers approach_door('portal-4')!
        vejo1_chat = Mock()
        vejo1_chat.raise_for_status = Mock()
        vejo1_chat.json.return_value = {
            "done": True,
            "done_reason": "stop",
            "message": {
                "content": json.dumps(
                    {
                        "name": "chat",
                        "arguments": {
                            "message": (
                                "Qual porta você quer se aproximar? Vejo 1: 1: à esquerda, a 1.9 m "
                                "(abertura ainda incerta). Pode responder pelo lado ou pelo número."
                            )
                        },
                    }
                )
            },
        }
        with patch("backend.agent.intent.requests.post", return_value=vejo1_chat):
            res_app_chat = parse_robot_intent("aproxime-se da porta", model="nara-pilot-v2-q8", context=ctx)
        self.assertEqual(res_app_chat.action.action_type, "approach_door")
        self.assertEqual(res_app_chat.action.target_id, "portal-4")

        # 3) Live Row 32 -> Row 33 flow: "atravesse a porta" on 1 uncertain door -> clean 1.5 m standoff offer
        # (NEVER "Vejo 1:") + arms pending_offer -> "sim" deterministically executes approach_door('portal-4')!
        agent = self.agent()
        agent.text_model_name = "nara-pilot-v2-q8"
        agent.door_dialogues = DoorDialogues()
        agent.landmark_dialogues = DoorDialogues(goal="navigate_to_landmark")
        agent.manual_door_dialogues = ManualDoorDialogues()
        agent.conversations = ConversationMemory()
        agent.pending_navigation = {}
        agent.pending_routes = {}
        agent.pending_offers = {}
        agent._pending_routes_lock = threading.Lock()
        agent._pending_nav_lock = threading.Lock()
        agent._pending_offers_lock = threading.Lock()
        agent.exploration = SimpleNamespace(active=False)
        agent.ros_node = SimpleNamespace(
            motion_epoch=3,
            last_decision={},
            stop_requested=False,
            is_continuous_motion_active=lambda: False,
            navigation=SimpleNamespace(active=False, snapshot=Mock(return_value={"active": False, "status": "idle"})),
        )
        agent.node_approach_door = Mock(return_value={"execution_result": "Aproximação frontal enviada ao Nav2."})
        agent.graph = agent._build_graph()

        row32_chat = Mock()
        row32_chat.raise_for_status = Mock()
        row32_chat.json.return_value = {
            "done": True,
            "done_reason": "stop",
            "message": {
                "content": json.dumps(
                    {
                        "name": "chat",
                        "arguments": {
                            "message": (
                                "Não consigo identificar com certeza se a passagem é aberta ou vedada. "
                                "Você prefere me aproximar a 1,5 m da porta, solicitar ajuda ou escolher outra direção?"
                            )
                        },
                    }
                )
            },
        }
        with (
            patch.dict(os.environ, {"NARA_AI_ENABLED": "1"}),
            patch("backend.agent.context.observed_context", side_effect=lambda _: copy.deepcopy(ctx)),
            patch("backend.agent.intent.requests.post", return_value=row32_chat),
        ):
            r1 = agent.process_command("atravesse a porta", conversation_id="conv-r105")
        self.assertIn("1,5 m", r1)
        self.assertNotIn("Vejo 1:", r1)
        self.assertIn("conv-r105", agent.pending_offers)
        self.assertEqual(agent.pending_offers["conv-r105"]["target_id"], "portal-4")

        with (
            patch.dict(os.environ, {"NARA_AI_ENABLED": "1"}),
            patch("backend.agent.context.observed_context", side_effect=lambda _: copy.deepcopy(ctx)),
            patch("backend.agent.intent.requests.post", side_effect=AssertionError("Single-offer 'sim' must be deterministic")),
        ):
            r2 = agent.process_command("sim", conversation_id="conv-r105")
        self.assertIn("Aproximação frontal enviada", r2)
        agent.node_approach_door.assert_called_once()
        self.assertEqual(agent.node_approach_door.call_args.args[0]["action_plan"].target_id, "portal-4")

        # 4) Safety boundaries on 1 door: contradicting side or anaphora='other' MUST fail closed (never guess!),
        # and single-door fallback question wording must NOT say "Qual porta...? Vejo 1:"!
        res_wrong_user = resolve_door(
            DoorReference(side="right", reference_text="direita"),
            ctx,
            "atravesse a porta da direita",
        )
        self.assertIsNone(res_wrong_user.target_id)
        self.assertNotIn("Vejo 1:", res_wrong_user.reply)
        self.assertNotIn("Qual porta", res_wrong_user.reply)

        res_wrong_model = resolve_door(
            DoorReference(side="right", reference_text="porta"),
            ctx,
            "aproxime-se da porta",
        )
        self.assertIsNone(res_wrong_model.target_id)

        res_other = resolve_door(
            DoorReference(anaphora="other", reference_text="outra"),
            ctx,
            "atravesse a outra porta",
        )
        self.assertIsNone(res_other.target_id)

    def test_pending_navigation_detour_accepts_sim_end_to_end_and_blocks_negation_or_estop(self):
        import copy
        import os
        import threading
        import time as _time
        import numpy as np
        from backend.agent.conversation import ConversationMemory
        from backend.agent.door_dialogue import DoorDialogues
        from backend.agent.intent import parse_robot_intent
        from backend.agent.manual_door import ManualDoorDialogues
        from backend.agent.navigation_goals import offer_detour

        scene = {
            "pose": [11.809, -0.281, -1.459],
            "pose_received_monotonic_s": 100.0,
            "epoch": 5,
            "generation": 1,
            "map_id": "door-lab",
            "frame_id": "map",
        }
        snapshot = {
            "frame_id": "map",
            "persistence": {"map_id": "door-lab", "localization": "slam_live"},
            "semantic_memory": {"last_visit_pose": list(scene["pose"])},
        }
        nav = SimpleNamespace(
            lock=threading.RLock(),
            grid=np.zeros((200, 200), dtype=np.int8),
            meta={"origin": [-20.0, -20.0], "resolution": 0.2},
            frame="map",
            active=False,
            send_nav2_goal=Mock(return_value=(True, "ok")),
            snapshot=Mock(return_value={"active": False, "status": "succeeded"}),
            cancel=Mock(),
        )
        node = SimpleNamespace(
            lock=threading.RLock(),
            mapping=SimpleNamespace(snapshot=Mock(return_value=snapshot), generation=1),
            navigation=nav,
            stop_requested=False,
            motion_epoch=5,
            last_decision={},
            is_continuous_motion_active=lambda: False,
        )
        agent = self.agent()
        agent.text_model_name = "nara-pilot-v2-q8"
        agent.ros_node = node
        agent.door_dialogues = DoorDialogues()
        agent.landmark_dialogues = DoorDialogues(goal="navigate_to_landmark")
        agent.manual_door_dialogues = ManualDoorDialogues()
        agent.conversations = ConversationMemory()
        agent.pending_navigation = {}
        agent.pending_routes = {}
        agent.pending_offers = {}
        agent._pending_routes_lock = threading.Lock()
        agent._pending_nav_lock = threading.Lock()
        agent._pending_offers_lock = threading.Lock()
        agent.exploration = SimpleNamespace(active=False)
        agent.graph = agent._build_graph()

        # 1) Obstacle stop offers Nav2 detour and stores pending_navigation['conv-detour']
        detour_prompt = offer_detour(
            agent,
            {"conversation_id": "conv-detour", "motion_epoch": 5, "original_goal": [12.1, -3.5, -1.459]},
            "⚠️ Frenagem automática ativada (obstáculo a 0.80m).",
        )
        self.assertIn("Deseja que eu tente contornar", detour_prompt)
        self.assertIn("conv-detour", agent.pending_navigation)
        saved_id = agent.pending_navigation["conv-detour"]["id"]

        ctx = {
            "scene_identity": copy.deepcopy(scene),
            "visible_portals": [],
            "telemetry": {"stop_latched": False, "lidar_front_m": 0.78},
        }
        # 2) Replying "sim" in the SAME conversation_id executes resume_navigation deterministically!
        with (
            patch.dict(os.environ, {"NARA_AI_ENABLED": "1"}),
            patch("backend.agent.context.observed_context", side_effect=lambda _: copy.deepcopy(ctx)),
            patch("backend.agent.context.scene_identity", return_value=copy.deepcopy(scene)),
            patch("backend.agent.intent.requests.post", side_effect=AssertionError("Pending detour 'sim' must not call Ollama")),
        ):
            reply = agent.process_command("sim", conversation_id="conv-detour")
        self.assertIn("Destino alcançado", reply)
        nav.send_nav2_goal.assert_called_once_with(12.1, -3.5, -1.459, expected_epoch=5)
        self.assertNotIn("conv-detour", agent.pending_navigation)

        # 3) Other explicit affirmations also work; negations, uncertain consent, and E-Stop fail closed!
        pn_ctx = {
            "pending_navigation": {"id": saved_id, "goal": "Contornar o obstáculo até o destino original."},
            "telemetry": {"stop_latched": False},
        }
        for accept_phrase in ("sim", "sim, pode contornar", "pode ir", "yes", "go ahead"):
            with self.subTest(accept_phrase=accept_phrase), patch(
                "backend.agent.intent.requests.post", side_effect=AssertionError("Must resolve deterministically")
            ):
                res_ok = parse_robot_intent(accept_phrase, model="nara-pilot-v2-q8", context=pn_ctx)
            self.assertEqual(res_ok.action.action_type, "resume_navigation")
            self.assertEqual(res_ok.action.target_id, saved_id)
            self.assertFalse(res_ok.clear_dialogue)

        cancel_reply = Mock()
        cancel_reply.raise_for_status = Mock()
        cancel_reply.json.return_value = {
            "done": True,
            "done_reason": "stop",
            "message": {"content": json.dumps({"name": "cancel_clarification", "arguments": {}})},
        }
        for reject_phrase in ("não", "não, deixa para lá", "talvez", "se conseguir, contorne", "você consegue contornar?"):
            with self.subTest(reject_phrase=reject_phrase), patch(
                "backend.agent.intent.requests.post", return_value=cancel_reply
            ):
                res_no = parse_robot_intent(reject_phrase, model="nara-pilot-v2-q8", context=pn_ctx)
            self.assertNotEqual(res_no.action.action_type, "resume_navigation")

        estop_pn_ctx = {**pn_ctx, "telemetry": {"stop_latched": True}}
        with patch("backend.agent.intent.requests.post", side_effect=AssertionError("Must fail closed at grounding gate")):
            res_estop = parse_robot_intent("sim", model="nara-pilot-v2-q8", context=estop_pn_ctx)
        self.assertEqual(res_estop.action.action_type, "chat")
        self.assertEqual(res_estop.routing.get("gate_reason"), "estop_latched")
        self.assertTrue(res_estop.clear_dialogue)

    def test_round3_single_door_pending_offer_blocks_side_steering_hijack_and_keeps_offer_for_sim(self):
        import copy
        import os
        import threading
        from backend.agent.conversation import ConversationMemory
        from backend.agent.door_dialogue import DoorDialogues
        from backend.agent.intent import parse_robot_intent
        from backend.agent.manual_door import ManualDoorDialogues

        scene = {
            "pose": [2.28, -3.35, -0.92],
            "pose_received_monotonic_s": 200.0,
            "epoch": 3,
            "generation": 1,
            "map_id": "door-lab",
            "frame_id": "map",
        }
        right_door = {
            "id": "portal-9",
            "side": "right",
            "bearing_deg": -28.0,
            "distance_m": 3.4,
            "state": "opening_uncertain",
        }
        ctx = {
            "scene_identity": copy.deepcopy(scene),
            "visible_portals": [copy.deepcopy(right_door)],
            "telemetry": {"stop_latched": False, "lidar_front_m": 2.4},
        }
        node = SimpleNamespace(
            lock=threading.RLock(),
            motion_epoch=3,
            stop_requested=False,
            safety_bridge_status="ready",
            frontal_distance=2.4,
            navigation=SimpleNamespace(active=False, snapshot=lambda: {}, send_nav2_goal=Mock(return_value=(True, "ok"))),
            mapping=SimpleNamespace(snapshot=lambda _n=1: {"persistence": {"map_id": "door-lab"}}, generation=1),
            last_decision={},
            is_continuous_motion_active=lambda: False,
        )
        agent = self.agent()
        agent.text_model_name = "nara-pilot-v2-q8"
        agent.ros_node = node
        agent.door_dialogues = DoorDialogues()
        agent.landmark_dialogues = DoorDialogues(goal="navigate_to_landmark")
        agent.manual_door_dialogues = ManualDoorDialogues()
        agent.conversations = ConversationMemory()
        agent.pending_navigation = {}
        agent.pending_routes = {}
        agent.pending_offers = {}
        agent._pending_routes_lock = threading.Lock()
        agent._pending_nav_lock = threading.Lock()
        agent._pending_offers_lock = threading.Lock()
        agent.exploration = SimpleNamespace(active=False)
        agent.node_approach_door = Mock(return_value={"execution_result": "Aproximação frontal enviada para portal-9."})
        agent.graph = agent._build_graph()

        # Turn 1: "atravesse a ṕorta" on unconfirmed right door -> grounding gate offers 1.5 m approach & arms pending_offer
        # Turn 1: "atravesse a ṕorta" on 1 uncertain door resolves deterministically BEFORE Ollama
        # into the clean 1.5 m standoff offer (and typo sanitization still applies on LLM calls)!
        with (
            patch.dict(os.environ, {"NARA_AI_ENABLED": "1"}),
            patch("backend.agent.context.observed_context", side_effect=lambda _: copy.deepcopy(ctx)),
            patch("backend.agent.intent.requests.post", side_effect=AssertionError("Single-door 'atravesse a ṕorta' must resolve deterministically")),
        ):
            r1 = agent.process_command("atravesse a ṕorta", conversation_id="conv-r3")
        self.assertIn("1,5 m", r1)
        self.assertIn("conv-r3", agent.pending_offers)

        # Turn 2: Non-matching prepositional side "a esquerda" while 1-door pending_offer is active
        # MUST NOT hijack into turn_left 10°! Must clarify cleanly and keep pending_offer alive!
        with (
            patch.dict(os.environ, {"NARA_AI_ENABLED": "1"}),
            patch("backend.agent.context.observed_context", side_effect=lambda _: copy.deepcopy(ctx)),
            patch("backend.agent.intent.requests.post", side_effect=AssertionError("Non-matching side during door offer must resolve deterministically")),
        ):
            r2 = agent.process_command("a esquerda", conversation_id="conv-r3")
        self.assertEqual(node.last_decision.get("action_type"), "chat")
        self.assertIn("não vejo nenhuma porta à esquerda", r2.lower())
        self.assertIn("dessa porta", r2.lower())
        self.assertNotIn("de essa porta", r2.lower())
        self.assertIn("conv-r3", agent.pending_offers)

        # Turn 3: Replying "sim" after clarification immediately executes approach_door(portal-9)!
        with (
            patch.dict(os.environ, {"NARA_AI_ENABLED": "1"}),
            patch("backend.agent.context.observed_context", side_effect=lambda _: copy.deepcopy(ctx)),
            patch("backend.agent.intent.requests.post", side_effect=AssertionError("Offer 'sim' must resolve deterministically")),
        ):
            r3 = agent.process_command("sim", conversation_id="conv-r3")
        self.assertEqual(node.last_decision.get("action_type"), "approach_door")
        self.assertEqual(node.last_decision.get("target_id"), "portal-9")
        self.assertIn("portal-9", r3)

        # Matching side "a direita" on 1-door right pending_offer executes approach_door (and fails closed under E-Stop)
        offer_ctx = {
            "visible_portals": [copy.deepcopy(right_door)],
            "pending_offer": {
                "tool": "approach_door",
                "target_id": "portal-9",
                "options": [{"tool": "approach_door", "target_id": "portal-9", "label": "aproximar a 1,5 m da porta"}],
                "invalidated": False,
            },
            "telemetry": {"stop_latched": False},
        }
        with patch("backend.agent.intent.requests.post", side_effect=AssertionError("Matching offer side is deterministic")):
            res_match = parse_robot_intent("a direita", model="nara-pilot-v2-q8", context=offer_ctx)
        self.assertEqual(res_match.action.action_type, "approach_door")
        self.assertEqual(res_match.action.target_id, "portal-9")

        estop_offer_ctx = {**offer_ctx, "telemetry": {"stop_latched": True}}
        with patch("backend.agent.intent.requests.post", side_effect=AssertionError("E-Stop gate must fail closed")):
            res_estop = parse_robot_intent("a direita", model="nara-pilot-v2-q8", context=estop_offer_ctx)
        self.assertEqual(res_estop.action.action_type, "chat")
        self.assertEqual(res_estop.routing.get("gate_reason"), "estop_latched")

        # Even if pending_offer dropped between frames, door-offer conversation_history STILL prevents
        # deterministic steering hijack AND intercepts accidental Ollama rotate("esquerda")!
        agent.pending_offers.clear()
        offer_hist = [
            {"role": "user", "content": "atravesse a porta"},
            {
                "role": "assistant",
                "content": "A abertura dessa porta ainda não está confirmada pelos sensores. Posso me aproximar a 1,5 m da porta para verificar com a câmera e o LiDAR?",
            },
        ]
        llm_rotate = Mock()
        llm_rotate.raise_for_status = Mock()
        llm_rotate.json.return_value = {
            "done": True,
            "done_reason": "stop",
            "message": {"content": json.dumps({"name": "rotate", "arguments": {"direction": "esquerda", "angle_deg": 30}})},
        }
        with (
            patch("backend.agent.context.observed_context", side_effect=lambda _: copy.deepcopy(ctx)),
            patch("backend.agent.intent.requests.post", return_value=llm_rotate),
        ):
            parsed_no_hijack = agent.node_parse_intent({
                "user_input": "a esquerda",
                "conversation_id": "conv-dropped",
                "conversation_history": offer_hist,
                "motion_epoch": 3,
            })
        self.assertEqual(parsed_no_hijack["action_plan"].action_type, "chat")
        self.assertNotIn(parsed_no_hijack["action_plan"].action_type, {"turn_left", "turn_right"})
        self.assertIn("dessa porta", parsed_no_hijack["action_plan"].explanation.lower())
        self.assertNotIn("de essa porta", parsed_no_hijack["action_plan"].explanation.lower())

    def test_round3_sanitize_llm_user_input_cleans_porta_diacritics_and_typos_with_zero_doors(self):
        from backend.agent.door_dialogue import door_options, question, sanitize_llm_user_input
        from backend.agent.intent import parse_robot_intent

        # 1) Sanitizer removes bogus consonant accents & unambiguous door typos while preserving valid PT-BR accents
        self.assertEqual(sanitize_llm_user_input("atravesse a ṕorta"), "atravesse a porta")
        self.assertEqual(sanitize_llm_user_input("Atravesse a ṔORTA à direita!"), "Atravesse a PORTA à direita!")
        self.assertEqual(sanitize_llm_user_input("aproxime-se da prta fechada"), "aproxime-se da porta fechada")
        self.assertEqual(sanitize_llm_user_input("vá para a prota da esquerda"), "vá para a porta da esquerda")
        self.assertEqual(sanitize_llm_user_input("quantas pórta e ṕortas existem?"), "quantas porta e portas existem?")
        self.assertEqual(
            sanitize_llm_user_input("ok, fique de fertente a porta fechada então"),
            "ok, fique de fertente a porta fechada então",
        )
        self.assertEqual(sanitize_llm_user_input("Não consigo ver a maçã, atenção!"), "Não consigo ver a maçã, atenção!")
        self.assertEqual(sanitize_llm_user_input("esqueeerda!"), "esqueeerda!")

        # 2) With doors==0, parse_robot_intent sends sanitized "porta" (NEVER "ṕorta"/"prta") to Ollama
        clarify_reply = Mock()
        clarify_reply.raise_for_status = Mock()
        clarify_reply.json.return_value = {
            "done": True,
            "done_reason": "stop",
            "message": {"content": json.dumps({"name": "clarify", "arguments": {"question": "Ainda não vejo nenhuma porta visível no momento."}})},
        }
        ctx_zero_doors = {
            "visible_portals": [],
            "conversation_history": [
                {"role": "user", "content": "atravesse a ṕorta"},
                {"role": "assistant", "content": "Ainda não vejo nenhuma porta visível."},
            ],
            "telemetry": {"stop_latched": False},
        }
        for raw_utt, expected_clean in (
            ("atravesse a ṕorta", "atravesse a porta"),
            ("aproxime-se da prta", "aproxime-se da porta"),
        ):
            with self.subTest(raw_utt=raw_utt), patch("backend.agent.intent.requests.post", return_value=clarify_reply) as mock_post:
                res = parse_robot_intent(raw_utt, model="nara-pilot-v2-q8", context=ctx_zero_doors)
            self.assertEqual(res.action.action_type, "chat")
            sent_messages = mock_post.call_args.kwargs["json"]["messages"]
            self.assertIn(expected_clean, sent_messages[-1]["content"])
            self.assertNotIn("ṕorta", sent_messages[-1]["content"])
            self.assertNotIn("prta", sent_messages[-1]["content"])
            # Historical user turns are sanitized too!
            hist_user = [m["content"] for m in sent_messages[1:-1] if m.get("role") == "user"]
            self.assertTrue(all("ṕorta" not in h for h in hist_user))

        # 3) PT-BR 1-door question uses natural contraction "dessa porta" (NEVER "de essa porta")
        sole = door_options([{"id": "p1", "bearing_deg": 0.0, "distance_m": 4.2, "state": "opening_uncertain"}])
        q_app = question(sole, goal="approach_door", lang="pt-BR")
        self.assertIn("Deseja se aproximar dessa porta?", q_app)
        self.assertNotIn("de essa porta", q_app)
        q_cross = question(sole, goal="cross_door", lang="pt-BR")
        self.assertIn("Deseja atravessar essa porta?", q_cross)

    def test_process_command_chat_in_flight_refcount_and_mapping_service_grace_window(self):
        import os
        import threading
        import time as _time
        from backend.agent.conversation import ConversationMemory
        from nara_rgbd_mapping import DEFAULT_CHAT_VLM_GRACE_S, MappingService

        node = SimpleNamespace(
            motion_epoch=1,
            last_decision={},
            chat_in_flight=False,
            last_chat_activity_at=None,
        )
        mapping_svc = MappingService.__new__(MappingService)
        mapping_svc.node = node

        agent = self.agent()
        agent.ros_node = node
        node.agent = agent
        agent.conversations = ConversationMemory()
        agent._chat_activity_lock = threading.Lock()
        agent._chat_in_flight_count = 0
        agent.chat_in_flight = False
        agent.last_turn_at = None

        # 1) Before any chat turn: MappingService._chat_recently_active() is False
        self.assertFalse(mapping_svc._chat_recently_active())

        # 2) Primary turn holds chat_in_flight=True while a fast concurrent conversation_only=True
        #    turn enters and exits — refcount (2 -> 1) MUST keep node.chat_in_flight True!
        primary_entered = threading.Event()
        allow_primary_finish = threading.Event()
        observed = {}

        def fake_invoke(state):
            if not state.get("conversation_only"):
                observed["in_primary_flag"] = bool(node.chat_in_flight)
                observed["in_primary_mapping"] = bool(mapping_svc._chat_recently_active())
                primary_entered.set()
                self.assertTrue(allow_primary_finish.wait(timeout=3.0))
                observed["after_concurrent_exit_flag"] = bool(node.chat_in_flight)
                observed["after_concurrent_exit_mapping"] = bool(mapping_svc._chat_recently_active())
                return {
                    "action_plan": RobotAction(action_type="chat", explanation="primary ok"),
                    "safety_approved": True,
                    "final_reply": "primary ok",
                }
            observed["in_concurrent_flag"] = bool(node.chat_in_flight)
            observed["in_concurrent_count"] = int(agent._chat_in_flight_count)
            return {
                "action_plan": RobotAction(action_type="chat", explanation="concurrent ok"),
                "safety_approved": True,
                "final_reply": "concurrent ok",
            }

        agent.graph = SimpleNamespace(invoke=fake_invoke)
        primary_result = {}

        def run_primary():
            primary_result["reply"] = agent.process_command("olá", conversation_id="conv-primary")

        with patch.dict(os.environ, {"NARA_AI_ENABLED": "1"}):
            t_primary = threading.Thread(target=run_primary)
            t_primary.start()
            self.assertTrue(primary_entered.wait(timeout=3.0))

            # Run concurrent conversation_only=True turn while primary is still blocked in invoke()
            c_reply = agent.process_command("que horas são?", conversation_only=True, conversation_id="conv-primary")
            self.assertEqual(c_reply, "concurrent ok")
            # Primary is STILL running -> chat_in_flight MUST stay True (count == 1)!
            self.assertTrue(node.chat_in_flight)
            self.assertEqual(agent._chat_in_flight_count, 1)
            self.assertTrue(mapping_svc._chat_recently_active())

            allow_primary_finish.set()
            t_primary.join(timeout=3.0)
            self.assertFalse(t_primary.is_alive())

        self.assertEqual(primary_result.get("reply"), "primary ok")
        self.assertTrue(observed.get("in_primary_flag"))
        self.assertTrue(observed.get("in_primary_mapping"))
        self.assertTrue(observed.get("in_concurrent_flag"))
        self.assertEqual(observed.get("in_concurrent_count"), 2)
        self.assertTrue(observed.get("after_concurrent_exit_flag"))
        self.assertTrue(observed.get("after_concurrent_exit_mapping"))

        # 3) After primary finishes: chat_in_flight is False, last_chat_activity_at is stamped,
        #    and MappingService._chat_recently_active() stays True within grace window & False after!
        self.assertFalse(node.chat_in_flight)
        self.assertFalse(agent.chat_in_flight)
        self.assertEqual(agent._chat_in_flight_count, 0)
        self.assertIsNotNone(node.last_chat_activity_at)
        self.assertTrue(mapping_svc._chat_recently_active(now=node.last_chat_activity_at + 1.0))
        self.assertFalse(
            mapping_svc._chat_recently_active(now=node.last_chat_activity_at + DEFAULT_CHAT_VLM_GRACE_S + 1.0)
        )

        # 4) Exception path inside graph.invoke() MUST cleanly decrement refcount back to 0
        #    and still record last_chat_activity_at!
        before_err_ts = float(node.last_chat_activity_at)
        _time.sleep(0.01)
        agent.graph = SimpleNamespace(invoke=Mock(side_effect=RuntimeError("boom")))
        with patch.dict(os.environ, {"NARA_AI_ENABLED": "1"}):
            with self.assertRaises(RuntimeError):
                agent.process_command("falha", conversation_id="conv-err")
        self.assertFalse(node.chat_in_flight)
        self.assertFalse(agent.chat_in_flight)
        self.assertEqual(agent._chat_in_flight_count, 0)
        self.assertGreaterEqual(float(node.last_chat_activity_at), before_err_ts)
        self.assertTrue(mapping_svc._chat_recently_active(now=float(node.last_chat_activity_at) + 0.5))

    def test_round4_node_cross_door_missing_kind_and_opposite_closed_door_never_crash(self):
        import threading
        import numpy as np
        from backend.agent.door_dialogue import DoorDialogues
        from backend.agent.manual_door import ManualDoorDialogues, offer

        scene = {
            "pose": [8.5, 0.0, -1.57],
            "pose_received_monotonic_s": 500.0,
            "epoch": 4,
            "generation": 1,
            "map_id": "door-lab",
            "frame_id": "map",
        }
        portal_14 = {
            "id": "portal-14",
            "x": 8.5,
            "y": -2.0,
            "yaw": -1.57,
            "width_m": 1.61,
            "frame_id": "map",
            "tracking_status": "confirmed",
        }
        portal_15_opposite = {
            "id": "portal-15",
            "x": 8.5,
            "y": 2.0,
            "yaw": 1.57,
            "width_m": 1.60,
            "frame_id": "map",
            "tracking_status": "confirmed",
        }
        closed_opposite_no_kind = {
            "id": "closed-door-102",
            "observed_portal_id": "portal-15",
            "position": [8.5, 2.0, 1.0],
            "frame_id": "map",
            "state": "closed_hypothesis",
            "age_s": 1.0,
        }
        snapshot = {
            "frame_id": "map",
            "persistence": {"map_id": "door-lab", "localization": "slam_live"},
            "semantic_memory": {
                "last_visit_pose": list(scene["pose"]),
                "portals": [portal_14, portal_15_opposite],
            },
            "closed_doors": [closed_opposite_no_kind],
            "door_opening_evidence": {},
        }
        nav = SimpleNamespace(
            lock=threading.RLock(),
            grid=np.zeros((200, 200), dtype=np.int8),
            meta={"origin": [-20.0, -20.0], "resolution": 0.2},
            frame="map",
            active=False,
            token="tok-4",
            version=1,
            send_nav2_goal=Mock(return_value=(True, "ok")),
            snapshot=Mock(return_value={"active": False, "status": "idle", "token": "tok-4"}),
            cancel=Mock(),
        )
        node = SimpleNamespace(
            lock=threading.RLock(),
            motion_epoch=4,
            stop_requested=False,
            mapping=SimpleNamespace(
                snapshot=Mock(return_value=snapshot),
                generation=1,
                detection_preview=Mock(return_value={}),
                request_event=Mock(return_value=True),
            ),
            navigation=nav,
            last_decision={},
            is_continuous_motion_active=lambda: False,
        )
        agent = self.agent()
        agent.ros_node = node
        agent.door_dialogues = DoorDialogues()
        agent.manual_door_dialogues = ManualDoorDialogues()
        agent.exploration = SimpleNamespace(active=False)

        # 1) manual_door.offer() directly with missing 'kind' (plain & glass) NEVER raises KeyError
        with patch("backend.agent.context.scene_identity", return_value=scene):
            plain_msg = offer(
                agent,
                {"conversation_id": "c-plain", "resolved_language": "pt-BR"},
                {"id": "portal-14", "state": "closed_hypothesis"},
                snapshot,
            )
            glass_msg = offer(
                agent,
                {"conversation_id": "c-glass", "resolved_language": "pt-BR"},
                {"id": "portal-14", "state": "closed_hypothesis", "glass_barrier_detected": True},
                snapshot,
            )
        self.assertIn("parece fechada", plain_msg.lower())
        self.assertIn("parece fechada", glass_msg.lower())
        self.assertEqual(agent.manual_door_dialogues.context("c-plain", scene, nav.snapshot())["kind"], "unknown")
        self.assertEqual(agent.manual_door_dialogues.context("c-glass", scene, nav.snapshot())["kind"], "glass_sliding")

        # 2) node_cross_door on portal-14 when context.py:998-1003 returns closed_hypothesis WITHOUT 'kind'
        #    NEVER crashes with KeyError: 'kind' and records manual_door_dialogues cleanly!
        obs_closed_no_kind = [
            {"id": "portal-14", "state": "closed_hypothesis", "opening_confirmed": False, "glass_barrier_detected": False},
            {"id": "portal-15", "state": "closed_hypothesis", "opening_confirmed": False, "glass_barrier_detected": True},
        ]
        state_cross = {
            "conversation_id": "c-r105-closed",
            "motion_epoch": 4,
            "resolved_language": "pt-BR",
            "reference_scene": dict(scene),
            "action_plan": RobotAction(action_type="cross_door", target_id="portal-14", explanation="cross"),
        }
        with (
            patch("backend.agent.context.current_door_observations", return_value=obs_closed_no_kind),
            patch("backend.agent.context.visible_portals", return_value=[portal_14, portal_15_opposite]),
            patch("backend.agent.context.scene_identity", return_value=scene),
        ):
            res_closed = agent.node_cross_door(state_cross)
        self.assertIn("parece fechada", res_closed["execution_result"].lower())
        pending_closed = agent.manual_door_dialogues.context("c-r105-closed", scene, nav.snapshot())
        self.assertEqual(pending_closed["door_id"], "portal-14")
        self.assertEqual(pending_closed["kind"], "unknown")

        # 3) node_cross_door on OPEN portal-14 with opposite closed glass door (portal-15) behind wheelchair:
        #    MUST NOT treat portal-15 as closed for portal-14 and MUST proceed to crossing portal-14!
        obs_open_with_opposite_closed = [
            {
                "id": "portal-14",
                "state": "open_measured",
                "opening_confirmed": True,
                "portal_geometry_verified": True,
                "width_m": 1.61,
            },
            {"id": "portal-15", "state": "closed_hypothesis", "opening_confirmed": False},
        ]
        state_open = {
            "conversation_id": "c-r105-open",
            "motion_epoch": 4,
            "resolved_language": "pt-BR",
            "reference_scene": dict(scene),
            "action_plan": RobotAction(action_type="cross_door", target_id="portal-14", explanation="cross"),
        }
        with (
            patch("backend.agent.context.current_door_observations", return_value=obs_open_with_opposite_closed),
            patch("backend.agent.context.visible_portals", return_value=[portal_14, portal_15_opposite]),
            patch("backend.agent.context.scene_identity", return_value=scene),
            patch("backend.agent.door_crossing.choose_observed_approach", return_value=None),
            patch("backend.agent.door_crossing.choose_observed_exit", return_value=None),
        ):
            # Stop right after passing the closed check (before real Nav2 loop) by simulating nav.grid=None
            nav.grid = None
            res_open = agent.node_cross_door(state_open)
        self.assertIn("aguarde o mapa slam", res_open["execution_result"].lower())
        self.assertIsNone(agent.manual_door_dialogues.context("c-r105-open", scene, nav.snapshot()))

        # 4) Blocked target_id='portal-14' MUST ignore a foreign closed_rec bound to observed_portal_id='portal-15'
        snapshot_blocked = {
            **snapshot,
            "door_opening_evidence": {"portal-14": {"status": "closed_or_glass", "blocking_surface_measured": True, "glass_hypothesis": True}},
        }
        node.mapping.snapshot = Mock(return_value=snapshot_blocked)
        state_foreign = {
            "conversation_id": "c-r105-foreign",
            "motion_epoch": 4,
            "resolved_language": "pt-BR",
            "reference_scene": dict(scene),
            "action_plan": RobotAction(action_type="cross_door", target_id="portal-14", explanation="cross"),
        }
        with (
            patch("backend.agent.context.current_door_observations", return_value=[{"id": "portal-14", "state": "opening_uncertain", "blocking_surface_measured": True}]),
            patch("backend.agent.context.visible_portals", return_value=[portal_14, portal_15_opposite]),
            patch("backend.agent.context.scene_identity", return_value=scene),
            patch("backend.agent.context._has_overlapping_closed_or_glass_cue", return_value=(True, closed_opposite_no_kind)),
        ):
            res_foreign = agent.node_cross_door(state_foreign)
        self.assertIn("parece fechada", res_foreign["execution_result"].lower())
        pending_foreign = agent.manual_door_dialogues.context("c-r105-foreign", scene, nav.snapshot())
        self.assertEqual(pending_foreign["door_id"], "portal-14")
        self.assertEqual(pending_foreign["observed_portal_id"], "portal-14")
        self.assertEqual(pending_foreign["kind"], "glass_sliding")

    def test_g3_episodic_breadcrumbs_zero_displacement_ban_and_user_room_naming(self):
        import copy
        import math
        import os
        import threading
        import numpy as np
        from backend.agent.conversation import ConversationMemory
        from backend.agent.door_dialogue import DoorDialogues
        from backend.agent.manual_door import ManualDoorDialogues
        from backend.agent.navigation_goals import navigate, resolve_place_or_viewpoint_pose
        from nara_visit_memory import VisitMemory

        # 1) Displacement-indexed VisitMemory breadcrumbs (never spams on stationary ticks!)
        mem = VisitMemory(None, "door-lab", autoload=False)
        mem.track_pose((6.0, 0.0, 0.0), None, {"frame_id": "map"}, stamp=10.0, visible_door_ids=["p1", "p2"])
        # Stationary 1 Hz ticks must NOT append duplicate breadcrumbs
        for t in (11.0, 12.0, 13.0, 14.0):
            mem.track_pose((6.05, 0.02, 0.02), None, {"frame_id": "map"}, stamp=t)
        self.assertEqual(len(mem.breadcrumbs), 1)
        self.assertEqual(mem.breadcrumbs[0]["visible_door_count"], 2)

        # Moving >= 0.50 m appends new breadcrumbs; arriving at Room 102 close pose (y=0.416) has 1 door
        mem.track_pose((9.0, 0.0, 0.0), None, {"frame_id": "map"}, stamp=15.0, visible_door_ids=["p1", "p2"])
        mem.track_pose((11.8, 0.416, math.pi / 2), None, {"frame_id": "map"}, stamp=20.0, visible_door_ids=["p1"])
        self.assertEqual(len(mem.breadcrumbs), 3)
        self.assertEqual(mem.breadcrumbs[1]["visible_door_count"], 2)
        self.assertEqual(mem.breadcrumbs[2]["visible_door_count"], 1)

        # User room naming persists and makes region navigable by name
        named = mem.set_region_user_name(None, "Corredor")
        self.assertIsNotNone(named)
        self.assertEqual(named["name"], "Corredor")
        self.assertTrue(named["user_named"])
        self.assertTrue(named["summary_evidence_sufficient"])

        nav = SimpleNamespace(
            lock=threading.RLock(),
            grid=np.zeros((200, 200), dtype=np.int8),
            meta={"origin": [-20.0, -20.0], "resolution": 0.2},
            frame="map",
            active=False,
            send_nav2_goal=Mock(return_value=(True, "ok")),
            snapshot=Mock(return_value={"active": False, "status": "succeeded"}),
            cancel=Mock(),
        )
        node = SimpleNamespace(
            lock=threading.RLock(),
            motion_epoch=6,
            stop_requested=False,
            safety_bridge_status="ready",
            frontal_distance=3.0,
            rear_distance=3.0,
            current_x=11.8,
            current_y=0.416,
            current_yaw=math.pi / 2,
            odom_received=100.0,
            mapping=SimpleNamespace(
                memory=mem,
                snapshot=lambda _n=1: {
                    "frame_id": "map",
                    "persistence": {"map_id": "door-lab", "localization": "slam_live"},
                    "semantic_memory": mem.snapshot(images=False),
                },
                generation=1,
            ),
            navigation=nav,
            last_decision={},
            is_continuous_motion_active=lambda: False,
        )

        # 2) "pode voltar ao corredor" while standing at y=0.416 MUST pick a distinct corridor pose >= 1.0 m away!
        pose_corridor, reason_corr = resolve_place_or_viewpoint_pose(node, mem.active_region)
        self.assertIsNotNone(pose_corridor)
        self.assertEqual(reason_corr, "distinct_region_pose")
        self.assertGreaterEqual(math.hypot(pose_corridor[0] - 11.8, pose_corridor[1] - 0.416), 1.0)

        # 3) "quando conseguia ver as duas portas" restores the exact 2-door viewpoint (9.0, 0.0, yaw=0.0)!
        pose_2d, reason_2d = resolve_place_or_viewpoint_pose(node, "__episodic_viewpoint__", min_visible_doors=2)
        self.assertEqual(reason_2d, "episodic_viewpoint")
        self.assertAlmostEqual(pose_2d[0], 9.0, places=2)
        self.assertAlmostEqual(pose_2d[1], 0.0, places=2)
        self.assertAlmostEqual(pose_2d[2], 0.0, places=2)

        # 4) Zero-displacement ban: NEVER replies "Destino alcançado" on < 0.35 m goal OR 0 m live Nav2 run!
        noop_reply = navigate(node, (11.85, 0.42, math.pi / 2), epoch=6)
        self.assertNotIn("Destino alcançado", noop_reply)
        self.assertIn("praticamente nesse ponto", noop_reply.lower())
        nav.send_nav2_goal.assert_not_called()

        # Simulate live Nav2 returning succeeded while pose stamp updated but robot moved 0.0 m
        def _fake_zero_move(*_a, **_kw):
            mem.latest_pose_received_monotonic_s += 2.0
            return (True, "ok")

        nav.send_nav2_goal = Mock(side_effect=_fake_zero_move)
        stuck_reply = navigate(node, (9.0, 0.0, 0.0), epoch=6)
        self.assertNotIn("Destino alcançado", stuck_reply)
        self.assertIn("sem deslocar", stuck_reply.lower())

        # 5) Full LangGraph end-to-end: user names room ("aqui é a sala de convivência") +
        #    episodic 2-door return + reverse arc command ("para a esquerda de ré")!
        nav.send_nav2_goal = Mock(return_value=(True, "ok"))
        agent = self.agent()
        agent.text_model_name = "nara-pilot-v2-q8"
        agent.ros_node = node
        agent.door_dialogues = DoorDialogues()
        agent.landmark_dialogues = DoorDialogues(goal="navigate_to_landmark")
        agent.manual_door_dialogues = ManualDoorDialogues()
        agent.conversations = ConversationMemory()
        agent.pending_navigation = {}
        agent.pending_routes = {}
        agent.pending_offers = {}
        agent._pending_routes_lock = threading.Lock()
        agent._pending_nav_lock = threading.Lock()
        agent._pending_offers_lock = threading.Lock()
        agent.exploration = SimpleNamespace(active=False)
        node.execute_arc_motion = Mock(return_value=(True, "Manobra de ré para a esquerda concluída: 0.75 m e 35.0°."))
        agent.graph = agent._build_graph()

        ctx_live = {
            "scene_identity": {
                "pose": [11.8, 0.416, math.pi / 2],
                "pose_received_monotonic_s": 100.0,
                "epoch": 6,
                "generation": 1,
                "map_id": "door-lab",
                "frame_id": "map",
            },
            "active_region": mem.active_region,
            "places": [{"id": mem.active_region, "name": "Corredor", "room_type": "corredor"}],
            "visible_portals": [],
            "telemetry": {"stop_latched": False},
        }
        with (
            patch.dict(os.environ, {"NARA_AI_ENABLED": "1"}),
            patch("backend.agent.context.observed_context", side_effect=lambda _: copy.deepcopy(ctx_live)),
            patch("backend.agent.intent.requests.post", side_effect=AssertionError("Deterministic G3/G4 must not call Ollama")),
        ):
            r_2d = agent.process_command(
                "quero que volte ao corredor quando conseguia ver as duas portas",
                conversation_id="conv-g3",
            )
            self.assertIn("Destino alcançado", r_2d)
            nav.send_nav2_goal.assert_called_once_with(9.0, 0.0, 0.0, expected_epoch=6)

            r_name = agent.process_command("aqui é a sala de convivência", conversation_id="conv-g3")
            self.assertIn("Sala de convivência", r_name)
            self.assertEqual(mem.regions[0]["name"], "Sala de convivência")

            r_arc = agent.process_command("para a esquerda de ré", conversation_id="conv-g3")
            self.assertIn("Manobra de ré para a esquerda concluída", r_arc)
            node.execute_arc_motion.assert_called_once_with(
                "backward", "left", distance_m=0.75, angle_deg=35.0, expected_epoch=6,
            )

            # Rear LiDAR < 0.55 m blocks reverse arc cleanly in node_safety_guard before executor!
            node.rear_distance = 0.50
            r_arc_blocked = agent.process_command("para a direita de ré", conversation_id="conv-g3")
            self.assertIn("bloqueada pelo sensor traseiro", r_arc_blocked.lower())
            self.assertEqual(node.execute_arc_motion.call_count, 1)

    def test_wave2_g1_single_landmark_routing_pending_followup_missing_offer_and_g3_no_spin_in_place(self):
        import copy
        import os
        import threading
        from backend.agent.conversation import ConversationMemory
        from backend.agent.door_dialogue import DoorDialogues
        from backend.agent.intent import parse_robot_intent, _resolve_landmark_with_single_fallback
        from backend.agent.landmark_reference import LandmarkReference
        from backend.agent.navigation_goals import resolve_place_or_viewpoint_pose

        # 1) Single matching table -> deterministic navigate_to_landmark (ZERO Ollama, ZERO "Vejo 1: 1:")
        ctx_one = {
            "active_region": "region-4",
            "landmarks": [
                {"id": "mesa-104", "label": "mesa", "bearing_deg": 28.0, "distance_m": 2.2, "region_id": "region-4"},
            ],
            "places": [{"id": "region-1", "name": "Corredor", "room_type": "corredor"}],
        }
        with patch("backend.agent.intent.requests.post", side_effect=AssertionError("Single landmark must not hit Ollama")):
            res_one = parse_robot_intent("Ir até a mesa livre", context=ctx_one, model="nara-pilot-v2-q8")
        self.assertEqual(res_one.action.action_type, "navigate_to_landmark")
        self.assertEqual(res_one.action.target_id, "mesa-104")

        # 2) Post-LLM hallucinated side on single table is stripped (never "Vejo 1: 1:"),
        #    while explicit user side mismatch ("à direita") still refuses honestly.
        tid_ok, _ = _resolve_landmark_with_single_fallback(
            LandmarkReference(label="mesa", side="left", reference_text="mesa livre"),
            ctx_one,
            "Ir até a mesa livre",
            "pt-BR",
        )
        self.assertEqual(tid_ok, "mesa-104")
        tid_bad, q_bad = _resolve_landmark_with_single_fallback(
            LandmarkReference(label="mesa", side="right", reference_text="direita"),
            ctx_one,
            "Ir até a mesa da direita",
            "pt-BR",
        )
        self.assertIsNone(tid_bad)
        self.assertIn("nessa direção", q_bad.lower())

        # 3) Room-scoped disambiguation: 2 tables in different regions -> active_region narrows cleanly
        ctx_two_rooms = {
            "active_region": "region-4",
            "landmarks": [
                {"id": "mesa-101", "label": "mesa", "bearing_deg": -20.0, "distance_m": 9.0, "region_id": "region-2"},
                {"id": "mesa-104", "label": "mesa", "bearing_deg": 28.0, "distance_m": 2.2, "region_id": "region-4"},
            ],
        }
        with patch("backend.agent.intent.requests.post", side_effect=AssertionError("Room-scoped single table must not hit Ollama")):
            res_room = parse_robot_intent("ir até a mesa", context=ctx_two_rooms, model="nara-pilot-v2-q8")
        self.assertEqual((res_room.action.action_type, res_room.action.target_id), ("navigate_to_landmark", "mesa-104"))

        # 4) 2 tables in same room -> Turn 1 opens pending_landmark, Turn 2 "1" picks mesa-left (NEVER region-1!)
        agent = NaraAgentSystem.__new__(NaraAgentSystem)
        agent.text_model_name = "nara-pilot-v2-q8"
        agent.vision_model_name = "qwen3.5:2b"
        agent.ollama_base_url = "http://localhost:11434"
        agent.door_dialogues = DoorDialogues()
        agent.landmark_dialogues = DoorDialogues(goal="navigate_to_landmark")
        agent.manual_door_dialogues = None
        agent.conversations = ConversationMemory()
        agent.pending_offers = {}
        agent.pending_navigation = {}
        agent.pending_routes = {}
        agent.command_lock = threading.Lock()
        agent.exploration = SimpleNamespace(active=False, stop=Mock())
        observe_mock = Mock(return_value={"accepted": True})
        scene = {"map_id": "m-w2", "generation": 1, "frame_id": "map", "epoch": 11, "pose": [0.0, -2.5, -1.5]}
        ctx_two_same = {
            "scene_identity": dict(scene),
            "active_region": "region-4",
            "places": [{"id": "region-1", "name": "Corredor", "room_type": "corredor"}],
            "landmarks": [
                {"id": "mesa-left", "label": "mesa", "bearing_deg": 32.0, "distance_m": 2.1, "region_id": "region-4"},
                {"id": "mesa-right", "label": "mesa", "bearing_deg": -28.0, "distance_m": 3.0, "region_id": "region-4"},
            ],
        }
        agent.ros_node = SimpleNamespace(
            lock=threading.RLock(),
            motion_epoch=11,
            stop_requested=False,
            last_decision={},
            safety_reason="",
            navigation=SimpleNamespace(active=False, frame="map"),
            mapping=SimpleNamespace(observe=observe_mock, memory=None),
        )
        agent.node_semantic_goal = Mock(return_value={"execution_result": "Meta de mesa enviada."})
        agent.node_navigate_place = Mock(side_effect=AssertionError("'1' follow-up must NEVER route to navigate_to_place/region-1!"))
        agent.graph = agent._build_graph()
        with (
            patch.dict(os.environ, {"NARA_AI_ENABLED": "1"}),
            patch("backend.agent.context.observed_context", side_effect=lambda _: copy.deepcopy(ctx_two_same)),
            patch("backend.agent.intent.requests.post", side_effect=AssertionError("Deterministic landmark disambig/followup must not hit Ollama")),
        ):
            r_disambig = agent.process_command("Ir até a mesa livre", conversation_id="conv-w2-lm")
            self.assertIn("Qual mesa", r_disambig)
            self.assertIn("Vejo 2", r_disambig)
            agent.node_semantic_goal.assert_not_called()

            r_pick_1 = agent.process_command("1", conversation_id="conv-w2-lm")
            self.assertIn("Meta de mesa enviada", r_pick_1)
            self.assertEqual(agent.node_semantic_goal.call_args.args[0]["action_plan"].target_id, "mesa-left")

            # 5) Missing object ("ir até o sofá") while stationary triggers non-blocking camera/VLM inspection!
            r_sofa = agent.process_command("ir até o sofá", conversation_id="conv-w2-lm")
            self.assertIn("inspeção focada da câmera", r_sofa.lower())
            observe_mock.assert_called_once_with("qwen3.5:2b")

        # 6) G3 episodic 2-door viewpoint prefers real distant corridor pose (12, 0, 0) over 0.0m in-place spin,
        #    and refuses honestly when already standing at that viewpoint!
        snap_spin = {
            "persistence": {"localization": "current_session"},
            "semantic_memory": {
                "active_region": "region-1",
                "last_visit_pose": (23.66, 0.13, -1.56),
                "breadcrumbs": [
                    {"x": 12.0, "y": 0.0, "yaw": 0.0, "frame_id": "map", "region_id": "region-1", "visible_door_count": 2},
                    {"x": 23.66, "y": 0.13, "yaw": -0.35, "frame_id": "map", "region_id": "region-1", "visible_door_count": 2},
                ],
                "regions": [{"id": "region-1", "name": "Corredor", "room_type": "corredor", "summary_evidence_sufficient": True}],
                "keyframes": [],
            },
        }
        fake_node = SimpleNamespace(
            navigation=SimpleNamespace(frame="map"),
            mapping=SimpleNamespace(snapshot=lambda _: snap_spin),
        )
        with patch("backend.agent.navigation_goals.free_pose", return_value=True):
            pose_ret, reason_ret = resolve_place_or_viewpoint_pose(fake_node, "__episodic_viewpoint__", min_visible_doors=2)
            self.assertEqual((pose_ret, reason_ret), ((12.0, 0.0, 0.0), "episodic_viewpoint"))

            # Now standing right at latest 2-door viewpoint -> Zero-Displacement Ban!
            snap_at = copy.deepcopy(snap_spin)
            snap_at["semantic_memory"]["last_visit_pose"] = (23.66, 0.13, -0.35)
            fake_node.mapping = SimpleNamespace(snapshot=lambda _: snap_at)
            pose_ban, reason_ban = resolve_place_or_viewpoint_pose(fake_node, "__episodic_viewpoint__", min_visible_doors=2)
            self.assertIsNone(pose_ban)
            self.assertEqual(reason_ban, "already_at_viewpoint")

    def test_wave3_ndarray_obstacle_points_direct_door_fastpath_and_num_ctx_cap(self):
        import numpy as np
        import requests
        from backend.agent.intent import parse_robot_intent, _capped_num_ctx

        # 1) _capped_num_ctx caps live nara-pilot-v2 chat calls at <= 2048 while preserving legacy defaults
        self.assertLessEqual(_capped_num_ctx("nara-pilot-v2-q8"), 2048)
        self.assertEqual(_capped_num_ctx("qwen2.5:3b"), 8192)

        # 2) Direct single-door commands ("atravesse a porta", "aproxime-se da porta", narrow Room 106)
        #    resolve deterministically in < 1 ms WITHOUT calling Ollama!
        ctx_open = {
            "visible_portals": [
                {"id": "portal-103", "bearing_deg": 2.0, "distance_m": 1.8, "width_m": 1.60, "state": "open_confirmed", "traversable": True},
            ],
        }
        ctx_narrow = {
            "visible_portals": [
                {"id": "portal-16", "bearing_deg": 0.0, "distance_m": 1.4, "width_m": 0.72, "state": "open_confirmed", "traversable": False},
            ],
        }
        with patch("backend.agent.intent.requests.post", side_effect=AssertionError("Direct door command must not hit Ollama")):
            r_cross = parse_robot_intent("atravesse a porta", model="nara-pilot-v2-q8", context=ctx_open)
            self.assertEqual((r_cross.action.action_type, r_cross.action.target_id), ("cross_door", "portal-103"))
            self.assertEqual(r_cross.source, "deterministic")

            r_app = parse_robot_intent("aproxime-se da porta", model="nara-pilot-v2-q8", context=ctx_open)
            self.assertEqual((r_app.action.action_type, r_app.action.target_id), ("approach_door", "portal-103"))

            r_narrow = parse_robot_intent("atravesse a porta", model="nara-pilot-v2-q8", context=ctx_narrow)
            self.assertEqual(r_narrow.action.action_type, "chat")
            self.assertEqual((r_narrow.routing or {}).get("gate_reason"), "narrow_door_blocked")

        # 3) Ambiguous 2-door "atravesse a porta" recovers cleanly into structured pending_door on Ollama timeout!
        ctx_two = {
            "visible_portals": [
                {"id": "door-l", "bearing_deg": 35.0, "distance_m": 2.2, "state": "opening_uncertain"},
                {"id": "door-r", "bearing_deg": -35.0, "distance_m": 2.3, "state": "opening_uncertain"},
            ],
        }
        with patch("backend.agent.intent.requests.post", side_effect=requests.Timeout("busy")):
            r_timeout = parse_robot_intent("atravesse a porta", model="nara-pilot-v2-q8", context=ctx_two)
        self.assertEqual(r_timeout.action.action_type, "chat")
        self.assertEqual(len(r_timeout.door_options or []), 2)
        self.assertIn("Qual porta", r_timeout.action.explanation)

        # 4) _dispatch_frontal_door_standoff & RecoveryService.candidates NEVER crash on np.ndarray obstacle_points!
        import threading
        import time
        from nara_recovery import RecoveryService
        agent = NaraAgentSystem.__new__(NaraAgentSystem)
        grid = np.zeros((40, 40), dtype=np.int8)
        meta = {"origin": [-5.0, -5.0], "resolution": 0.25}
        now = time.monotonic()
        pts_front = np.array([[2.0, 0.2], [2.1, -0.3]], dtype=np.float64)
        pts_front.setflags(write=False)
        pts_rear = np.array([[-1.5, 0.1], [-1.6, -0.1]], dtype=np.float64)
        pts_rear.setflags(write=False)
        nav = SimpleNamespace(
            lock=threading.RLock(),
            active=False,
            grid=grid,
            meta=meta,
            frame="map",
            path_cost=lambda *_a, **_kw: None,
            costmap_snapshot=lambda: None,
            local_costmap_frame=None,
            local_costmap_snapshot=lambda: None,
        )
        node = SimpleNamespace(
            lock=threading.RLock(),
            motion_epoch=3,
            stop_requested=False,
            navigation=nav,
            scan_times={"front": now, "rear": now},
            obstacle_points={"front": pts_front, "rear": pts_rear},
            safety_rays={"front": {"origin": [0.0, 0.0], "ends": [[2.0, 0.0]], "hits": [True]},
                         "rear": {"origin": [0.0, 0.0], "ends": [[-1.5, 0.0]], "hits": [True]}},
            mapping=SimpleNamespace(lock=threading.RLock(), packet=None),
        )
        agent.ros_node = node
        agent.exploration = SimpleNamespace(active=False)
        door_geom = {"id": "portal-1", "x": 2.5, "y": 0.0, "yaw": 0.0, "width_m": 1.6, "frame_id": "map"}
        view_geom = {"side": 1.0, "distance_m": 2.5, "bearing_deg": 0.0}
        with patch("backend.agent.door_crossing.compute_frontal_inspection_pose", return_value=[]) as mock_standoff:
            res_standoff = agent._dispatch_frontal_door_standoff(
                {"motion_epoch": 3, "deadline": time.monotonic() + 5.0},
                "portal-1",
                (0.0, 0.0, 0.0),
                {"persistence": {"map_id": "m1"}, "semantic_memory": {"last_visit_pose": (0.0, 0.0, 0.0)}},
                door_geom,
                view_geom,
            )
        self.assertIsNone(res_standoff)  # No ValueError: truth value of an array!
        self.assertEqual(mock_standoff.call_args.kwargs["lidar_points_map"].shape, (2, 2))
        rec = RecoveryService(node, lambda: None)
        self.assertEqual(rec.candidates(), [])  # Merged np.ndarray cleanly (empty because packet=None)

    def test_wave4_room103_jamb_cross_narrow_door_priority_and_sofa_sim_followup(self):
        import copy
        import os
        import threading
        import numpy as np
        from backend.agent.conversation import ConversationMemory
        from backend.agent.door_dialogue import DoorDialogues
        from backend.agent.intent import parse_robot_intent
        from backend.agent.state import RobotAction

        # 1) Fix B: narrow door (0.71 m) with closed leaf (width_m=None on leaf, paired_frame_geometry=0.707)
        #    MUST emit narrow_door_blocked (< 0.80 m) BEFORE generic standoff offer!
        ctx_narrow_leaf = {
            "visible_portals": [
                {
                    "id": "closed-door-5",
                    "observed_portal_id": "portal-5",
                    "bearing_deg": 0.0,
                    "distance_m": 2.08,
                    "width_m": None,
                    "paired_frame_geometry": {"width_m": 0.707},
                    "state": "opening_uncertain",
                },
            ],
        }
        with patch("backend.agent.intent.requests.post", side_effect=AssertionError("Narrow door must resolve deterministically")):
            res_n = parse_robot_intent("atravesse a porta", model="nara-pilot-v2-q8", context=ctx_narrow_leaf)
        self.assertEqual(res_n.action.action_type, "chat")
        self.assertEqual((res_n.routing or {}).get("gate_reason"), "narrow_door_blocked")
        self.assertIn("0.71 m", res_n.action.explanation)
        self.assertNotIn("1,5 m", res_n.action.explanation)

        # 2) Fix C: "ir até o sofá" auto-starts observe (no stale pending_offer) AND follow-up "sim"
        #    acknowledges cleanly instead of falling through to Ollama -> "Qual cadeira? Vejo 6"!
        agent = NaraAgentSystem.__new__(NaraAgentSystem)
        agent.text_model_name = "nara-pilot-v2-q8"
        agent.vision_model_name = "qwen3.5:2b"
        agent.ollama_base_url = "http://localhost:11434"
        agent.door_dialogues = DoorDialogues()
        agent.landmark_dialogues = DoorDialogues(goal="navigate_to_landmark")
        agent.manual_door_dialogues = None
        agent.conversations = ConversationMemory()
        agent.pending_offers = {}
        agent.pending_navigation = {}
        agent.pending_routes = {}
        agent.command_lock = threading.Lock()
        agent.exploration = SimpleNamespace(active=False, stop=Mock())
        observe_mock = Mock(return_value={"accepted": True})
        scene = {"map_id": "m-w4", "generation": 1, "frame_id": "map", "epoch": 15, "pose": [0.0, -2.5, -1.5]}
        ctx_chairs_only = {
            "scene_identity": dict(scene),
            "landmarks": [
                {"id": f"chair-{i}", "label": "cadeira", "bearing_deg": -30.0 + i * 12.0, "distance_m": 2.0}
                for i in range(6)
            ],
        }
        agent.ros_node = SimpleNamespace(
            lock=threading.RLock(),
            motion_epoch=15,
            stop_requested=False,
            last_decision={},
            safety_reason="",
            navigation=SimpleNamespace(active=False, frame="map"),
            mapping=SimpleNamespace(observe=observe_mock, memory=None),
        )
        agent.node_semantic_goal = Mock(side_effect=AssertionError("Must not navigate to chairs on 'sim'!"))
        agent.graph = agent._build_graph()
        with (
            patch.dict(os.environ, {"NARA_AI_ENABLED": "1"}),
            patch("backend.agent.context.observed_context", side_effect=lambda _: copy.deepcopy(ctx_chairs_only)),
            patch("backend.agent.intent.requests.post", side_effect=AssertionError("Auto-observe + 'sim' ack must not hit Ollama")),
        ):
            r_sofa = agent.process_command("ir até o sofá", conversation_id="conv-w4-sofa")
            self.assertIn("inspeção focada da câmera", r_sofa.lower())
            self.assertNotIn("conv-w4-sofa", agent.pending_offers)
            r_sim = agent.process_command("sim", conversation_id="conv-w4-sofa")
            self.assertIn("andamento", r_sim.lower())
            self.assertNotIn("cadeira", r_sim.lower())

        # 3) Fix A: Room 103 node_cross_door with target_id="jamb-d6a66d447f91" (open_confirmed) resolves
        #    geometrically to bound portal-4 (instead of failing "Não tenho uma porta recentemente confirmada")!
        grid = np.zeros((80, 80), dtype=np.int8)
        meta = {"origin": [15.0, -5.0], "resolution": 0.25}
        portal4 = {
            "id": "portal-4", "frame_id": "map", "x": 23.6, "y": 2.30, "yaw": -1.57,
            "width_m": 1.60, "tracking_status": "confirmed", "observation_stamps": [10.0],
        }
        jamb_geom = {
            "id": "jamb-d6a66d447f91", "frame_id": "map", "x": 23.48, "y": 2.33, "yaw": -1.57,
            "width_m": 1.59,
        }
        snap_r103 = {
            "frame_id": "map", "sensor_age_s": 0.1,
            "persistence": {"map_id": "m-r103", "localization": "current_session"},
            "semantic_memory": {"last_visit_pose": (23.5, 0.2, 1.57), "last_visit_stamp": 10.0, "portals": [portal4]},
        }
        nav_r103 = SimpleNamespace(
            lock=threading.RLock(), active=False, frame="map", grid=grid, meta=meta, version=1,
            send_nav2_goal=Mock(return_value=(True, "ok")),
            record_door_clearance=Mock(),
            snapshot=lambda: {"status": "succeeded", "result": "succeeded"},
        )
        mapping_r103 = SimpleNamespace(
            lock=threading.RLock(), generation=1, detection_preview={"received_at": 10.0},
            packet=None,
            snapshot=lambda _n=1: copy.deepcopy(snap_r103),
            request_event=Mock(),
        )
        node_r103 = SimpleNamespace(
            lock=threading.RLock(), motion_epoch=7, stop_requested=False,
            navigation=nav_r103, mapping=mapping_r103,
            cancel_continuous_motion=Mock(),
        )
        agent_r103 = NaraAgentSystem.__new__(NaraAgentSystem)
        agent_r103.ros_node = node_r103
        agent_r103.exploration = SimpleNamespace(active=False)
        agent_r103.door_dialogues = DoorDialogues()
        fake_rt = SimpleNamespace(
            portal_has_binding=lambda pid, *_a: pid == "portal-4",
            portal_mechanism_evidence=lambda pid: {"portal_id": pid, "state": "mechanism_open"} if pid == "portal-4" else None,
            mechanism_remains_open=lambda _ev: True,
        )
        obs_jamb = [{
            "id": "jamb-d6a66d447f91", "state": "open_measured", "width_m": 1.59,
            "distance_m": 2.31, "bearing_deg": 1.0, "portal_geometry_verified": False,
        }]
        with (
            patch("backend.doors.bound_device_runtime", return_value=fake_rt),
            patch("backend.agent.context.current_door_observations", return_value=obs_jamb),
            patch("backend.agent.context.current_door_geometry", return_value=jamb_geom),
            patch("backend.agent.context.current_portal_jambs_match", return_value=True),
            patch("backend.agent.context.visible_portals", return_value=[portal4]),
            patch("backend.agent.door_crossing.choose_observed_approach", return_value=(23.6, 1.0, 1.57)),
            patch("backend.agent.door_crossing.choose_observed_exit", return_value=(23.6, 3.6, 1.57)),
        ):
            out = agent_r103.node_cross_door({
                "action_plan": RobotAction(action_type="cross_door", target_id="jamb-d6a66d447f91", explanation="cross"),
                "motion_epoch": 7,
                "conversation_id": "conv-r103",
                "resolved_language": "pt-BR",
            })
        self.assertNotIn("Não tenho uma porta recentemente confirmada", out["execution_result"])
        nav_r103.send_nav2_goal.assert_called()

    def test_wave5_bound_open_portal_passes_gate_and_closed_narrow_leaf_inherits_width_by_bearing(self):
        import copy
        import math
        import os
        import threading
        from backend.agent.conversation import ConversationMemory
        from backend.agent.door_dialogue import DoorDialogues

        # 1) Room 103 (R10#18): bound motorized portal-4 returns state='opening_uncertain' from context.py
        #    (bound_mechanism_required), BUT live JointState confirms mechanism_open -> MUST pass
        #    direct_door_grounding_gate into cross_door(portal-4), while mechanism_not_open stays blocked!
        agent = NaraAgentSystem.__new__(NaraAgentSystem)
        agent.text_model_name = "nara-pilot-v2-q8"
        agent.vision_model_name = "qwen3.5:2b"
        agent.ollama_base_url = "http://localhost:11434"
        agent.door_dialogues = DoorDialogues()
        agent.landmark_dialogues = DoorDialogues(goal="navigate_to_landmark")
        agent.manual_door_dialogues = None
        agent.conversations = ConversationMemory()
        agent.pending_offers = {}
        agent.pending_navigation = {}
        agent.pending_routes = {}
        agent.command_lock = threading.Lock()
        agent.exploration = SimpleNamespace(active=False, stop=Mock())
        mem_portals = [
            {"id": "portal-4", "frame_id": "map", "x": 23.54, "y": 2.31, "yaw": -1.57, "width_m": 1.59},
            {"id": "portal-5", "frame_id": "map", "x": 23.71, "y": -1.75, "yaw": 1.57, "width_m": 0.712},
        ]
        agent.ros_node = SimpleNamespace(
            lock=threading.RLock(),
            motion_epoch=21,
            stop_requested=False,
            last_decision={},
            safety_reason="",
            navigation=SimpleNamespace(active=False, frame="map"),
            mapping=SimpleNamespace(lock=threading.RLock(), memory=SimpleNamespace(portals=mem_portals)),
        )
        agent.node_cross_door = Mock(return_value={"execution_result": "Travessia Room 103 iniciada."})
        agent.graph = agent._build_graph()

        ctx_r103 = {
            "scene_identity": {"map_id": "m5", "generation": 1, "frame_id": "map", "epoch": 21, "pose": [23.54, 0.08, math.pi / 2]},
            "visible_portals": [
                {"id": "portal-4", "bearing_deg": 0.0, "distance_m": 2.24, "width_m": 1.59, "state": "opening_uncertain"},
            ],
        }
        rt_open = SimpleNamespace(portal_mechanism_evidence=lambda pid: {"portal_id": pid, "state": "mechanism_open"} if pid == "portal-4" else None)
        rt_closed = SimpleNamespace(portal_mechanism_evidence=lambda pid: {"portal_id": pid, "state": "mechanism_not_open"} if pid == "portal-4" else None)
        with (
            patch.dict(os.environ, {"NARA_AI_ENABLED": "1"}),
            patch("backend.agent.context.observed_context", side_effect=lambda _: copy.deepcopy(ctx_r103)),
            patch("backend.doors.bound_device_runtime", return_value=rt_open),
            patch("backend.agent.intent.requests.post", side_effect=AssertionError("Must resolve deterministically")),
        ):
            r_open = agent.process_command("atravesse a porta", conversation_id="conv-w5-103")
        self.assertIn("Travessia Room 103 iniciada", r_open)
        self.assertEqual(agent.node_cross_door.call_args.args[0]["action_plan"].target_id, "portal-4")

        agent.node_cross_door.reset_mock()
        with (
            patch.dict(os.environ, {"NARA_AI_ENABLED": "1"}),
            patch("backend.agent.context.observed_context", side_effect=lambda _: copy.deepcopy(ctx_r103)),
            patch("backend.doors.bound_device_runtime", return_value=rt_closed),
            patch("backend.agent.intent.requests.post", side_effect=AssertionError("Must resolve deterministically")),
        ):
            r_closed = agent.process_command("atravesse a porta", conversation_id="conv-w5-103-closed")
        agent.node_cross_door.assert_not_called()
        self.assertIn("abertura", r_closed.lower())

        # 2) Room 106 (R10#20): closed-door-c9e50564a4dc WITHOUT observed_portal_id and width_m=None
        #    inherits portal-5's 0.712 m width by bearing -> emits narrow_door_blocked (< 0.80 m) BEFORE door_not_open!
        ctx_r106 = {
            "scene_identity": {"map_id": "m5", "generation": 1, "frame_id": "map", "epoch": 21, "pose": [23.71, 0.40, -math.pi / 2]},
            "visible_portals": [
                {"id": "closed-door-c9e50564a4dc", "bearing_deg": 0.0, "distance_m": 2.15, "width_m": None, "state": "closed_hypothesis"},
            ],
        }
        with (
            patch.dict(os.environ, {"NARA_AI_ENABLED": "1"}),
            patch("backend.agent.context.observed_context", side_effect=lambda _: copy.deepcopy(ctx_r106)),
            patch("backend.doors.bound_device_runtime", return_value=None),
            patch("backend.agent.intent.requests.post", side_effect=AssertionError("Must resolve deterministically")),
        ):
            r_narrow = agent.process_command("atravesse a porta", conversation_id="conv-w5-106")
        agent.node_cross_door.assert_not_called()
        self.assertIn("0.71 m", r_narrow)
        self.assertNotIn("1,5 m", r_narrow)
        self.assertEqual((agent.ros_node.last_decision.get("binary_routing") or {}).get("gate_reason"), "narrow_door_blocked")

        # 3) node_vision_describer caps qwen3.5:2b num_ctx <= 2048 by default (prevents ctx=8192 swap drift)
        import time
        agent.vision_model_name = "qwen3.5:2b"
        agent.ollama_base_url = "http://127.0.0.1:11434"
        agent.ros_node.last_camera_time = time.monotonic()
        agent.ros_node.camera_frame_seq = 7
        agent.ros_node.get_latest_frame_b64 = Mock(return_value="ZmFrZQ==")
        captured_vlm = {}
        def _fake_vlm_post(_url, json=None, timeout=None):
            captured_vlm["payload"] = json
            resp = Mock()
            resp.raise_for_status = Mock()
            resp.json = Mock(return_value={"message": {"content": "Um corredor com uma porta à frente."}})
            return resp
        with (
            patch.dict(os.environ, {"NARA_VLM_NUM_CTX": "", "NARA_OLLAMA_NUM_CTX": ""}, clear=False),
            patch("backend.agent.graph.requests.post", side_effect=_fake_vlm_post),
        ):
            vlm_out = agent.node_vision_describer({
                "user_input": "descreva a cena",
                "resolved_language": "pt-BR",
                "action_plan": RobotAction(action_type="describe_scene", explanation="Descrever cena"),
            })
        self.assertIn("corredor", vlm_out["execution_result"])
        self.assertLessEqual(captured_vlm["payload"]["options"]["num_ctx"], 2048)

    def test_wave6_bound_portal4_live_jamb_open_confirmed_passes_gate_and_fail_closed_when_blocked(self):
        import copy
        import math
        import os
        import threading
        from backend.agent.conversation import ConversationMemory
        from backend.agent.door_dialogue import DoorDialogues

        agent = NaraAgentSystem.__new__(NaraAgentSystem)
        agent.text_model_name = "nara-pilot-v2-q8"
        agent.vision_model_name = "qwen3.5:2b"
        agent.ollama_base_url = "http://localhost:11434"
        agent.door_dialogues = DoorDialogues()
        agent.landmark_dialogues = DoorDialogues(goal="navigate_to_landmark")
        agent.manual_door_dialogues = None
        agent.conversations = ConversationMemory()
        agent.pending_offers = {}
        agent.pending_navigation = {}
        agent.pending_routes = {}
        agent.command_lock = threading.Lock()
        agent.exploration = SimpleNamespace(active=False, stop=Mock())
        agent.ros_node = SimpleNamespace(
            lock=threading.RLock(),
            motion_epoch=31,
            stop_requested=False,
            last_decision={},
            safety_reason="",
            navigation=SimpleNamespace(active=False, frame="map"),
            mapping=SimpleNamespace(lock=threading.RLock(), memory=SimpleNamespace(portals=[
                {"id": "portal-4", "frame_id": "map", "x": 23.54, "y": 2.31, "yaw": -math.pi / 2, "width_m": 1.59},
            ])),
        )
        agent.node_cross_door = Mock(return_value={"execution_result": "Travessia Room 103 via jamb->portal-4."})
        agent.graph = agent._build_graph()

        # Live Room 103 (R11#05): portal-4 bound + open (1.75 m), live detector emits jamb-ac66a26234d3
        # with opening_status='open_confirmed' -> MUST pass direct_door_grounding_gate into cross_door!
        ctx_jamb_open = {
            "scene_identity": {"map_id": "m6", "generation": 1, "frame_id": "map", "epoch": 31, "pose": [23.89, 0.04, math.pi / 2]},
            "visible_portals": [
                {"id": "jamb-ac66a26234d3", "bearing_deg": 0.0, "distance_m": 2.23, "width_m": 1.59,
                 "state": "opening_uncertain", "opening_status": "open_confirmed"},
            ],
        }
        rt_open = SimpleNamespace(
            portal_mechanism_evidence=lambda pid: (
                {"portal_id": pid, "binding_id": "portal-4", "state": "mechanism_open"}
                if pid == "jamb-ac66a26234d3" else None
            ),
        )
        with (
            patch.dict(os.environ, {"NARA_AI_ENABLED": "1"}),
            patch("backend.agent.context.observed_context", side_effect=lambda _: copy.deepcopy(ctx_jamb_open)),
            patch("backend.doors.bound_device_runtime", return_value=rt_open),
            patch("backend.agent.intent.requests.post", side_effect=AssertionError("Must resolve deterministically")),
        ):
            r_open = agent.process_command("atravesse a porta", conversation_id="conv-w6-jamb-open")
        self.assertIn("Travessia Room 103", r_open)
        self.assertEqual(agent.node_cross_door.call_args.args[0]["action_plan"].target_id, "jamb-ac66a26234d3")

        # Fail-closed check: if blocking_surface_measured=True, NEVER promote even with mechanism_open!
        agent.node_cross_door.reset_mock()
        ctx_jamb_blocked = copy.deepcopy(ctx_jamb_open)
        ctx_jamb_blocked["visible_portals"][0]["blocking_surface_measured"] = True
        ctx_jamb_blocked["visible_portals"][0]["state"] = "closed_hypothesis"
        with (
            patch.dict(os.environ, {"NARA_AI_ENABLED": "1"}),
            patch("backend.agent.context.observed_context", side_effect=lambda _: copy.deepcopy(ctx_jamb_blocked)),
            patch("backend.doors.bound_device_runtime", return_value=rt_open),
            patch("backend.agent.intent.requests.post", side_effect=AssertionError("Must resolve deterministically")),
        ):
            r_blocked = agent.process_command("atravesse a porta", conversation_id="conv-w6-jamb-blocked")
        agent.node_cross_door.assert_not_called()
        self.assertEqual((agent.ros_node.last_decision.get("binary_routing") or {}).get("gate_reason"), "door_not_open")
        self.assertIn("fechada", r_blocked.lower())


if __name__ == "__main__":
    unittest.main()
