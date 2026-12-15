"""Multi-turn discourse focus, anaphora, safe 'perto', and cognitive explainability tests."""
import copy
import json
import math
import os
import sys
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "nara-sim/src/smartwheelchair/scripts"))

from backend.agent.context import observed_context
from backend.agent.conversation import ConversationMemory
from backend.agent.door_dialogue import DoorDialogues, DoorReference, door_options, resolve_door
from backend.agent.explainability import ExplainabilityLedger, build_cognitive_explain
from backend.agent.graph import NaraAgentSystem
from backend.agent.intent import parse_robot_intent
from backend.agent.landmark_reference import LandmarkReference, resolve_landmark


def _tool_reply(name, args):
    reply = Mock()
    reply.json.return_value = {
        "message": {"tool_calls": [{"function": {"name": name, "arguments": args}}]},
        "done": True,
        "load_duration": 1_200_000,
        "prompt_eval_count": 210,
        "prompt_eval_duration": 18_500_000,
        "eval_count": 24,
        "eval_duration": 95_000_000,
    }
    return reply


SCENE = {"pose": [0.0, 0.0, 0.0], "epoch": 1, "generation": 2, "map_id": "lab", "frame_id": "map"}
TWO_DOORS = [
    {"id": "door-left", "bearing_deg": 35.0, "distance_m": 2.0, "state": "opening_uncertain"},
    {"id": "door-right", "bearing_deg": -30.0, "distance_m": 3.5, "state": "open_measured"},
]


class MultiTurnContextTests(unittest.TestCase):
    def _agent(self):
        agent = NaraAgentSystem.__new__(NaraAgentSystem)
        agent.text_model_name = "qwen2.5:3b"
        agent.vision_model_name = "qwen3.5:2b"
        agent.ollama_base_url = "http://localhost:11434"
        agent.door_dialogues = DoorDialogues()
        agent.landmark_dialogues = DoorDialogues(goal="navigate_to_landmark")
        agent.conversations = ConversationMemory()
        agent.pending_navigation = {}
        agent.pending_routes = {}
        agent.exploration = SimpleNamespace(active=False)
        agent.ros_node = SimpleNamespace(
            motion_epoch=1,
            last_decision={},
            execute_motion=Mock(),
            stop_robot=Mock(),
            stop_requested=False,
            navigation=SimpleNamespace(active=False, snapshot=Mock(return_value={"status": "idle", "active": False})),
        )
        agent.node_cross_door = Mock(return_value={"execution_result": "Nav2 recebeu a porta observada."})
        agent.node_semantic_goal = Mock(return_value={"execution_result": "Meta de marco enviada ao Nav2."})
        agent.graph = agent._build_graph()
        return agent

    def test_post_count_door_listing_resolves_ordinal_followup_and_invalidates_on_scene_change(self):
        agent = self._agent()
        ctx = {"scene_identity": copy.deepcopy(SCENE), "visible_portals": copy.deepcopy(TWO_DOORS)}
        with (
            patch.dict(os.environ, {"NARA_AI_ENABLED": "1", "NARA_BINARY_ROUTER": "0"}),
            patch("backend.agent.context.observed_context", side_effect=lambda _: copy.deepcopy(ctx)),
            patch(
                "backend.agent.intent.requests.post",
                side_effect=[
                    _tool_reply("query_visible_doors", {}),
                    _tool_reply("cross_door", {"side": "unspecified", "option": 2, "reference_text": "2"}),
                ],
            ),
        ):
            first = agent.process_command("quantas portas você vê?", conversation_id="post-count")
            self.assertIn("Vejo 2", first)
            agent.node_cross_door.assert_not_called()

            second = agent.process_command("vai na 2", conversation_id="post-count")
            self.assertIn("Nav2 recebeu", second)
            self.assertEqual(agent.node_cross_door.call_args.args[0]["action_plan"].target_id, "door-right")

        # After moving/changing pose, stale displayed list must NOT authorize "a segunda".
        agent2 = self._agent()
        ctx2 = {"scene_identity": copy.deepcopy(SCENE), "visible_portals": copy.deepcopy(TWO_DOORS)}
        with (
            patch.dict(os.environ, {"NARA_AI_ENABLED": "1", "NARA_BINARY_ROUTER": "0"}),
            patch("backend.agent.context.observed_context", side_effect=lambda _: copy.deepcopy(ctx2)),
            patch(
                "backend.agent.intent.requests.post",
                side_effect=[
                    _tool_reply("query_visible_doors", {}),
                    _tool_reply("cross_door", {"side": "unspecified", "option": 2, "reference_text": "segunda"}),
                ],
            ),
        ):
            agent2.process_command("quantas portas?", conversation_id="moved-user")
            ctx2["scene_identity"]["pose"] = [1.5, 0.0, 0.0]
            moved_reply = agent2.process_command("a segunda", conversation_id="moved-user")
            self.assertIn("mudaram", moved_reply)
            agent2.node_cross_door.assert_not_called()

    def test_single_listed_door_resolves_demonstrative_essa(self):
        agent = self._agent()
        one_door = [TWO_DOORS[0]]
        ctx = {"scene_identity": copy.deepcopy(SCENE), "visible_portals": copy.deepcopy(one_door)}
        with (
            patch.dict(os.environ, {"NARA_AI_ENABLED": "1", "NARA_BINARY_ROUTER": "0"}),
            patch("backend.agent.context.observed_context", side_effect=lambda _: copy.deepcopy(ctx)),
            patch(
                "backend.agent.intent.requests.post",
                side_effect=[
                    _tool_reply("query_visible_doors", {}),
                    _tool_reply("cross_door", {"side": "unspecified", "option": None, "anaphora": "this", "reference_text": "essa"}),
                ],
            ),
        ):
            agent.process_command("quantas portas você vê?", conversation_id="essa-user")
            agent.process_command("atravesse essa", conversation_id="essa-user")
        self.assertEqual(agent.node_cross_door.call_args.args[0]["action_plan"].target_id, "door-left")

    def test_contrastive_a_outra_resolves_alternative_after_refused_door_even_under_busy_lock(self):
        agent = self._agent()
        snapshot = {
            "frame_id": "map",
            "persistence": {"map_id": "lab"},
            "semantic_memory": {"last_visit_pose": [0.0, 0.0, 0.0]},
        }
        mapping = SimpleNamespace(
            snapshot=Mock(return_value=snapshot),
            generation=2,
            detection_preview={},
            request_event=Mock(return_value=True),
        )
        agent.ros_node.mapping = mapping
        real_cross = NaraAgentSystem.node_cross_door.__get__(agent, NaraAgentSystem)
        agent.node_cross_door = Mock(
            side_effect=lambda st: real_cross(st)
            if st["action_plan"].target_id == "door-left"
            else {"execution_result": "Meta direita aceita."}
        )
        agent.graph = agent._build_graph()
        ctx = {"scene_identity": copy.deepcopy(SCENE), "visible_portals": copy.deepcopy(TWO_DOORS)}

        with (
            patch.dict(os.environ, {"NARA_AI_ENABLED": "1", "NARA_BINARY_ROUTER": "0"}),
            patch("backend.agent.context.observed_context", side_effect=lambda _: copy.deepcopy(ctx)),
            patch("backend.agent.context.current_door_observations", return_value=TWO_DOORS),
            patch(
                "backend.agent.intent.requests.post",
                side_effect=[
                    _tool_reply("cross_door", {"side": "left", "option": None, "reference_text": "esquerda"}),
                    # Even if Qwen infers opposite side without lexical evidence in "tenta a outra",
                    # grounding picks up lexical "outra" -> anaphora='other' -> excludes refused door-left.
                    _tool_reply("cross_door", {"side": "right", "option": None, "reference_text": "a outra"}),
                ],
            ),
        ):
            refused = agent.process_command("atravesse a porta da esquerda", conversation_id="contrast-user")
            self.assertIn("abertura livre", refused)

            # Verify atomic update_pending survives even if a concurrent read-only turn holds busy.
            busy_ticket, _ = agent.door_dialogues.begin("contrast-user", SCENE)
            agent._retain_crossing_choice(
                {"conversation_id": "contrast-user", "reference_scene": SCENE},
                attempted_id="door-left",
            )
            agent.door_dialogues.finish("contrast-user", busy_ticket)

            second = agent.process_command("tenta a outra", conversation_id="contrast-user")
            self.assertIn("Meta direita aceita", second)
            self.assertEqual(agent.node_cross_door.call_args.args[0]["action_plan"].target_id, "door-right")

    def test_contrastive_nao_essa_a_outra_resolves_while_bare_negation_stays_vetoed(self):
        ctx = {
            "visible_portals": TWO_DOORS,
            "pending_door": {
                "options": door_options(TWO_DOORS),
                "invalidated": False,
                "last_target_id": "door-left",
                "excluded_ids": ["door-left"],
            },
        }
        with patch(
            "backend.agent.intent.requests.post",
            return_value=_tool_reply("cross_door", {"side": "unspecified", "anaphora": "other", "reference_text": "a outra"}),
        ):
            ok = parse_robot_intent("não essa, a outra", context=ctx, binary_router=False)
            self.assertEqual((ok.action.action_type, ok.action.target_id), ("cross_door", "door-right"))

            vetoed_bare = parse_robot_intent("não essa", context=ctx, binary_router=False)
            self.assertEqual(vetoed_bare.action.action_type, "chat")
            self.assertTrue(vetoed_bare.clear_dialogue)

            vetoed_verb = parse_robot_intent("não atravesse essa, a outra", context=ctx, binary_router=False)
            self.assertEqual(vetoed_verb.action.action_type, "chat")
            self.assertTrue(vetoed_verb.clear_dialogue)

        # Scene change invalidates anaphora='other' so stale exclusion never dispatches.
        stale_res = resolve_door(
            DoorReference(anaphora="other", reference_text="a outra"),
            {"visible_portals": TWO_DOORS, "discourse_focus": {"invalidated": True, "last_target_door_id": "door-left"}},
            "a outra",
        )
        self.assertIsNone(stale_res.target_id)

    def test_chega_mais_perto_never_grounds_proximity_nearest_on_pending_doors_or_tables(self):
        door_ctx = {
            "visible_portals": TWO_DOORS,
            "pending_door": {"options": door_options(TWO_DOORS), "invalidated": False},
        }
        for phrase in ("chega mais perto", "chegue mais perto da porta", "aproxima mais perto", "chega perto"):
            with self.subTest(phrase=phrase):
                res = resolve_door(
                    DoorReference(proximity="nearest", reference_text=phrase),
                    door_ctx,
                    phrase,
                )
                self.assertIsNone(res.target_id, f"'{phrase}' falsely resolved proximity='nearest'")

        # Genuine comparative phrasing STILL resolves the nearest door (2.0 m vs 3.5 m).
        for phrase in ("a mais próxima", "a porta mais perto", "vai na mais próxima"):
            with self.subTest(comparative=phrase):
                res = resolve_door(
                    DoorReference(proximity="nearest", reference_text=phrase),
                    door_ctx,
                    phrase,
                )
                self.assertEqual(res.target_id, "door-left")

        # Same safety check on landmarks (two tables separated by 1.5 m).
        table_ctx = {
            "landmarks": [
                {"id": "table-near", "label": "mesa", "bearing_deg": 25.0, "distance_m": 1.8},
                {"id": "table-far", "label": "mesa", "bearing_deg": -25.0, "distance_m": 3.4},
            ]
        }
        tid, _ = resolve_landmark(
            LandmarkReference(label="mesa", proximity="nearest", reference_text="chega mais perto"),
            table_ctx,
            "chega mais perto da mesa",
        )
        self.assertIsNone(tid)
        tid_ok, _ = resolve_landmark(
            LandmarkReference(label="mesa", proximity="nearest", reference_text="a mesa mais perto"),
            table_ctx,
            "vai na mesa mais perto",
        )
        self.assertEqual(tid_ok, "table-near")

    def test_alias_tables_store_numbered_pending_options_and_support_livre_and_ordinal_and_other(self):
        agent = self._agent()
        ctx = {
            "scene_identity": copy.deepcopy(SCENE),
            "landmarks": [
                {"id": "t-left", "label": "banco", "label_aliases": ["banco", "mesa"], "bearing_deg": 32.0, "distance_m": 2.1},
                {"id": "t-right", "label": "banco", "label_aliases": ["banco", "mesa"], "bearing_deg": -28.0, "distance_m": 3.2},
            ],
        }
        with (
            patch.dict(os.environ, {"NARA_AI_ENABLED": "1", "NARA_BINARY_ROUTER": "0"}),
            patch("backend.agent.context.observed_context", side_effect=lambda _: copy.deepcopy(ctx)),
            patch(
                "backend.agent.intent.requests.post",
                side_effect=[
                    _tool_reply("navigate_to_landmark", {"label": "mesa livre"}),
                    _tool_reply("navigate_to_landmark", {"label": "mesa", "option": 2, "reference_text": "2"}),
                    _tool_reply("navigate_to_landmark", {"label": "mesa", "anaphora": "other", "reference_text": "a outra"}),
                ],
            ),
        ):
            first = agent.process_command("vai na mesa livre", conversation_id="table-multi")
            self.assertIn("Qual mesa", first)
            self.assertIn("1:", first)
            self.assertIn("2:", first)
            self.assertIn("à esquerda", first)
            self.assertIn("à direita", first)
            agent.node_semantic_goal.assert_not_called()

            second = agent.process_command("vai na 2", conversation_id="table-multi")
            self.assertIn("Meta de marco", second)
            self.assertEqual(agent.node_semantic_goal.call_args.args[0]["action_plan"].target_id, "t-right")

            third = agent.process_command("tenta a outra mesa", conversation_id="table-multi")
            self.assertIn("Meta de marco", third)
            self.assertEqual(agent.node_semantic_goal.call_args.args[0]["action_plan"].target_id, "t-left")

        # Relative state negation ("que não está ocupada") is allowed when selecting a table.
        with patch(
            "backend.agent.intent.requests.post",
            return_value=_tool_reply("navigate_to_landmark", {"label": "mesa", "side": "left", "reference_text": "esquerda"}),
        ):
            ok = parse_robot_intent("me leve na mesa da esquerda que não está ocupada", context=ctx, binary_router=False)
            self.assertEqual((ok.action.action_type, ok.action.target_id), ("navigate_to_landmark", "t-left"))

    def test_door_dialogues_evicts_idle_sessions_at_capacity_and_conversation_preserves_inflight(self):
        now = [10.0]
        store = DoorDialogues(capacity=2, clock=lambda: now[0])
        t1, _ = store.begin("u1", SCENE)
        store.finish("u1", t1, options=door_options(TWO_DOORS), scene=SCENE)
        now[0] = 11.0
        t2, _ = store.begin("u2", SCENE)
        store.finish("u2", t2)
        now[0] = 12.0
        # Capacity 2 with idle entries -> evicts oldest idle ('u1') cleanly instead of failing closed!
        t3, _ = store.begin("u3", SCENE)
        self.assertIsNot(t3, False)
        store.finish("u3", t3)
        self.assertNotIn("u1", store.entries)
        self.assertIn("u3", store.entries)

        # ConversationMemory must never evict an in-flight mission turn across 15 concurrent notices/turns.
        mem = ConversationMemory(turns=5)
        mission_ticket, _ = mem.begin("sess", "siga o corredor até a segunda porta")
        for idx in range(15):
            mem.notice("sess", f"ev-{idx}", f"Aviso {idx}")
            ct, _ = mem.begin("sess", f"pergunta {idx}")
            mem.finish("sess", ct, f"resposta {idx}")
        self.assertEqual(mem.active_request("sess"), "siga o corredor até a segunda porta")
        mem.finish("sess", mission_ticket, "Porta atravessada com sucesso.")
        _, hist = mem.begin("sess", "concluiu?")
        self.assertTrue(any("Porta atravessada com sucesso." in m["content"] for m in hist))

    def test_observed_context_sorts_nearest_landmarks_adds_side_and_active_mission(self):
        objects = [
            {
                "id": f"obj-{i}",
                "label": "mesa",
                "semantic_status": "multi_view_supported",
                "frame_id": "map",
                "x": float(30 - i),
                "y": 1.0 if i % 2 == 0 else -1.0,
            }
            for i in range(25)
        ]
        snapshot = {
            "frame_id": "map",
            "sensor_age_s": 0.1,
            "persistence": {"map_id": "lab", "localization": "slam_live"},
            "objects": objects,
            "semantic_memory": {"last_visit_pose": [0.0, 0.0, 0.0], "active_region": "region-corridor", "portals": []},
        }
        node = SimpleNamespace(
            lock=threading.RLock(),
            last_scan_time=0.0,
            frontal_distance=2.0,
            stop_requested=False,
            motion_epoch=3,
            navigation=SimpleNamespace(active=True),
            exploration=SimpleNamespace(active=False),
            route_mission={"status": "running", "stage": "advancing", "ordinal": 2, "side": "right", "observed": 1, "progress_m": 4.2},
            mapping=SimpleNamespace(snapshot=Mock(return_value=snapshot), generation=1),
        )
        ctx = observed_context(node)
        self.assertEqual(len(ctx["landmarks"]), 20)
        # Nearest object is obj-24 (x=6.0) rather than obj-0 (x=30.0).
        self.assertEqual(ctx["landmarks"][0]["id"], "obj-24")
        self.assertIn(ctx["landmarks"][0]["side"], {"left", "right", "front"})
        self.assertEqual(ctx["active_region"], "region-corridor")
        self.assertEqual(ctx["active_mission"]["kind"], "corridor_mission")
        self.assertEqual(ctx["active_mission"]["observed_doors"], 1)


class CognitiveExplainabilityTests(unittest.TestCase):
    def test_explain_is_pure_handles_offline_and_redacts_secrets_and_images(self):
        offline = build_cognitive_explain({"status": "offline"})
        self.assertEqual(offline["status"], "offline")
        self.assertIn("offline", offline["summary_pt"].lower())
        self.assertEqual(offline["active_vetoes"], [])
        self.assertTrue(offline["authority_boundary"]["independent_safety_invariant"])
        self.assertFalse(offline["authority_boundary"]["llm_can_command_velocity"])
        self.assertFalse(offline["authority_boundary"]["llm_can_bypass_estop"])

        state = {
            "status": "online",
            "stop_latched": True,
            "motion_epoch": 7,
            "safety_reason": "Obstáculo frontal a 0.45 m; ação bloqueada",
            "safety_bridge": {"status": "odom_tf_watchdog", "age_s": 0.85, "epoch": 7, "enabled": False},
            "safety_scan_ages_s": {"front": 0.12, "rear": 0.72},
            "odom_age_s": 0.9,
            "laser": {"front": 0.45, "left": 2.0, "right": 2.0},
            "vision": {"thumbnail": "SUPER_LARGE_BASE64_IMAGE", "password": "secret"},
            "decision": {
                "action_type": "forward",
                "intent_source": "ollama",
                "intent_latency_ms": 312.4,
                "llm_telemetry": {"load_ms": 1.1, "prompt_tokens": 420},
                "token": "LEAKED_TOKEN_SHOULD_NOT_APPEAR",
            },
            "navigation": {
                "events": [
                    {"event": "EVENT_DOOR_CLEARANCE_BLOCKED", "occupied_lanes": 2},
                    {"event": "EVENT_TABLE_KNEE_BLOCKED", "surface_samples": 74},
                ]
            },
            "handle_inspection": {
                "active": True,
                "door_id": "door-glass-1",
                "views_confirmed": 2,
                "views_required": 3,
                "oldest_view_age_s": 125.5,
                "freshness_window_s": 120.0,
                "stage": "gathering_views",
            },
            "handle_preflight": {"status": "blocked", "surface_samples": 12, "unknown_samples": 40},
            "active_state_node": "SAFETY_GUARD",
        }
        orch = {
            "events": [
                {"graph": "commands", "node": "parse_intent", "status": "completed", "duration_s": 0.312},
                {"graph": "commands", "node": "safety_guard", "status": "completed", "duration_s": 0.002},
            ]
        }
        manual_pull = {
            "active": True,
            "stage": "interrupted",
            "door_id": "door-glass-1",
            "force_n": 8.4,
            "torque_nm": 0.4,
            "grip_confirmed": False,
            "arm_interlock_reason": "arm_deployed",
            "feedback_fault": {"violations": ["force_limit"]},
            "detail": "A força medida no punho excedeu o limite",
        }
        state_before = copy.deepcopy(state)
        orch_before = copy.deepcopy(orch)
        pull_before = copy.deepcopy(manual_pull)

        explained = build_cognitive_explain(state, orch, manual_pull)

        # Strict purity: inputs untouched.
        self.assertEqual(state, state_before)
        self.assertEqual(orch, orch_before)
        self.assertEqual(manual_pull, pull_before)

        # Valid JSON serialization without NaN/secrets/thumbnails.
        dumped = json.dumps(explained, ensure_ascii=False, allow_nan=False)
        self.assertNotIn("SUPER_LARGE_BASE64_IMAGE", dumped)
        self.assertNotIn("LEAKED_TOKEN", dumped)

        codes = {v["code"] for v in explained["active_vetoes"]}
        for expected_code in (
            "estop_latched",
            "bridge_stale",
            "odom_tf_watchdog",
            "lidar_rear_stale",
            "odom_tf_stale",
            "frontal_obstacle",
            "door_blocked",
            "handle_views_expired",
            "grip_preflight_blocked",
            "arm_interlock",
            "manual_pull_fault",
            "table_knee_occupied",
        ):
            self.assertIn(expected_code, codes, f"Missing expected veto code: {expected_code}")

        # Handle inspection fields & LangGraph trace fields.
        hi = explained["handle_inspection"]
        self.assertTrue(hi["active"])
        self.assertEqual(hi["views_confirmed"], 2)
        self.assertEqual(hi["views_required"], 3)
        self.assertAlmostEqual(hi["oldest_view_age_s"], 125.5)
        self.assertEqual(hi["remaining_freshness_s"], 0.0)

        trace = explained["langgraph_trace"]
        self.assertEqual(trace["active_intent"], "forward")
        self.assertEqual(trace["provider"], "ollama")
        self.assertAlmostEqual(trace["latency_ms"], 312.4)
        self.assertEqual([n["node"] for n in trace["latest_nodes"]], ["parse_intent", "safety_guard"])

    def test_explain_reports_incomplete_handle_views_and_antigravity_provider(self):
        state = {
            "status": "online",
            "stop_latched": False,
            "safety_bridge": {"status": "clear", "age_s": 0.05, "enabled": True},
            "safety_scan_ages_s": {"front": 0.05, "rear": 0.05},
            "laser": {"front": 3.5},
            "decision": {
                "action_type": "chat",
                "intent_source": "antigravity",
                "intent_latency_ms": 840.0,
            },
            "handle_inspection": {
                "active": True,
                "door_id": "door-2",
                "views_confirmed": 2,
                "views_required": 3,
                "oldest_view_age_s": 40.0,
                "stage": "gathering_views",
            },
        }
        explained = build_cognitive_explain(state)
        self.assertEqual(explained["langgraph_trace"]["provider"], "antigravity")
        self.assertEqual(explained["handle_inspection"]["remaining_freshness_s"], 80.0)
        codes = [v["code"] for v in explained["active_vetoes"]]
        self.assertIn("handle_views_incomplete", codes)
        self.assertNotIn("handle_views_expired", codes)

    def test_explainability_ledger_ring_buffer_and_jsonl_export(self):
        ledger = ExplainabilityLedger(maxlen=3, clock=lambda: 42.0)
        for idx in range(5):
            ledger.record(
                layer="safety_bridge" if idx % 2 == 0 else "intent_router",
                verdict="veto",
                veto_code=f"code_{idx}",
                human_explanation_pt=f"Explicação {idx}",
                measured_evidence={
                    "idx": idx,
                    "password": "secret",
                    "password_hash": "hash123",
                    "door_password": "pin",
                    "consent_token": "tok-c",
                    "mission_token": "tok-m",
                },
            )
        snap = ledger.snapshot(limit=10)
        self.assertEqual([r["veto_code"] for r in snap], ["code_2", "code_3", "code_4"])
        for secret_key in ("password", "password_hash", "door_password", "consent_token", "mission_token"):
            self.assertNotIn(secret_key, snap[0]["measured_evidence"])
        filtered = ledger.snapshot(layer="safety_bridge")
        self.assertEqual([r["veto_code"] for r in filtered], ["code_2", "code_4"])
        lines = [json.loads(line) for line in ledger.export_jsonl().splitlines()]
        self.assertEqual(len(lines), 3)

    def test_c05_explainability_chain_of_custody_and_assistance_clear_statuses(self):
        # Direct caller with chain_of_custody (no explicit freshness_window_s) must use 240 s window, not 120 s.
        state = {
            "status": "online",
            "stop_latched": False,
            "safety_bridge": {"status": "assistance_complete", "age_s": 0.05, "enabled": True},
            "handle_observation": {
                "active": True,
                "door_id": "door-glass",
                "views_confirmed": 3,
                "views_required": 3,
                "oldest_view_age_s": 180.0,
                "freshness_basis": "chain_of_custody",
                "stage": "views_ready",
            },
        }
        explained = build_cognitive_explain(state)
        self.assertEqual(explained["handle_inspection"]["freshness_window_s"], 240.0)
        self.assertEqual(explained["handle_inspection"]["remaining_freshness_s"], 60.0)
        codes = {v["code"] for v in explained["active_vetoes"]}
        self.assertNotIn("handle_views_expired", codes)
        self.assertNotIn("bridge_assistance_complete", codes)

        state_wait = {**state, "safety_bridge": {"status": "assistance_waiting", "age_s": 0.05, "enabled": True}}
        self.assertNotIn("bridge_assistance_waiting", {v["code"] for v in build_cognitive_explain(state_wait)["active_vetoes"]})

    def test_c05_attempt_table_fallback_respects_command_lock_and_dedicated_lock(self):
        agent = NaraAgentSystem.__new__(NaraAgentSystem)
        agent.command_lock = threading.Lock()
        agent._table_fallback_lock = threading.Lock()
        agent.table_arrival = {"owner": "conv-1", "table_id": "t1", "fallback": Mock()}

        # When command_lock is held by an active /api/chat command, fallback skips cleanly without blocking.
        with agent.command_lock:
            self.assertIsNone(agent.attempt_table_fallback("conv-1", {"status": "occupied"}))

        # When _table_fallback_lock is held by another poll, concurrent fallback skips cleanly without racing.
        with agent._table_fallback_lock:
            self.assertIsNone(agent.attempt_table_fallback("conv-1", {"status": "occupied"}))

    def test_c06_intent_prompts_cover_at_handle_hedged_consent_corridor_and_nearest_door(self):
        from backend.agent import intent as intent_mod

        self.assertIn("follow_corridor", intent_mod._STATIC_GENERAL_PROMPT)
        self.assertIn("mais próxima", intent_mod._STATIC_PENDING_DOOR_PROMPT)
        self.assertIn("proximity", intent_mod._STATIC_PENDING_DOOR_PROMPT)

        # Verify AtHandleTurn & awaiting_consent prompt payloads sent to Ollama contain the new few-shot guidance.
        captured = []

        def fake_post(_url, json, timeout):
            captured.append(json)
            resp = Mock()
            resp.json.return_value = {"message": {"content": '{"choice":"status"}'}, "done": True}
            return resp

        with patch("backend.agent.intent.requests.post", side_effect=fake_post):
            parse_robot_intent(
                "sim",
                context={"pending_manual_door": {"door_id": "d1", "stage": "at_handle", "choices": ["status", "cancel"]}},
                binary_router=True,
            )
            parse_robot_intent(
                "Talvez possa começar esse trecho.",
                context={"pending_manual_door": {"door_id": "d1", "stage": "awaiting_consent", "choices": ["authorize_pull", "status", "cancel"]}},
                binary_router=True,
            )
        at_handle_msgs = captured[0]["messages"]
        self.assertTrue(any(m.get("role") == "user" and m.get("content") == "sim" for m in at_handle_msgs[:-1]))
        consent_msgs = captured[1]["messages"]
        self.assertTrue(any("Talvez" in str(m.get("content", "")) for m in consent_msgs[:-1]))


if __name__ == "__main__":
    unittest.main()
