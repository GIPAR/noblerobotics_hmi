"""Referência de supervisor semântico para ROS 2 Jazzy + LangGraph.

Integração necessária: Nav2/Collision Monitor devem publicar APENAS em
``/noblenara/alfa/cmd_vel/safe``; esta ponte deve ser a única publicadora em
``/noblenara/alfa/cmd_vel``. Não execute junto ao nara_agent_node.py atual.
"""

from __future__ import annotations

import argparse
import json
import math
import threading
import time
from typing import Literal

import rclpy
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import Twist
from langchain_ollama import ChatOllama
from langgraph.graph import END, START, StateGraph
from nav2_msgs.action import NavigateToPose
from pydantic import BaseModel, Field
from rclpy.action import ActionClient
from rclpy.node import Node
from sensor_msgs.msg import LaserScan

from nara_spatial_core import (
    AccessibilityPolicy,
    MAP_FRAME,
    SpatialMissionState,
    choose_accessible_goal,
)


class ParsedIntent(BaseModel):
    semantic_tags: list[str] = Field(description="Rótulos canônicos presentes no grafo")
    min_width_m: float = Field(default=0.90, ge=0.90, le=2.0)
    require_step_free: Literal[True] = True


class SafetyNavigationBridge(Node):
    """Único escritor de cmd_vel final; callbacks/timer independem do LLM."""

    def __init__(self, robot: str = "alfa") -> None:
        super().__init__("nara_spatial_safety_bridge")
        prefix = f"/noblenara/{robot}"
        self._lock = threading.RLock()
        self._estop = False
        self._last_scan_time = 0.0
        self._front_m: float | None = None
        self._last_cmd_time = 0.0
        self._incoming = Twist()
        self._goal_handle = None
        self._goal_epoch = 0
        self._nav_status = "idle"
        self._publisher = self.create_publisher(Twist, f"{prefix}/cmd_vel", 10)
        self.create_subscription(Twist, f"{prefix}/cmd_vel/safe", self._on_cmd, 10)
        self.create_subscription(LaserScan, f"{prefix}/scan", self._on_scan, 10)
        self._nav = ActionClient(self, NavigateToPose, f"{prefix}/navigate_to_pose")
        self.create_timer(1.0 / 30.0, self._tick)

    def _on_scan(self, msg: LaserScan) -> None:
        if not math.isfinite(msg.angle_increment) or msg.angle_increment == 0:
            return
        values = []
        for i, distance in enumerate(msg.ranges):
            angle = msg.angle_min + i * msg.angle_increment
            if abs(math.atan2(math.sin(angle), math.cos(angle))) > math.radians(25):
                continue
            if math.isinf(distance) and distance > 0:
                values.append(msg.range_max)
            elif math.isfinite(distance) and msg.range_min <= distance <= msg.range_max:
                values.append(distance)
        with self._lock:
            self._front_m = min(values) if values else None
            self._last_scan_time = time.monotonic()
            if not self._motion_allowed_locked():
                self._publisher.publish(Twist())

    def _on_cmd(self, msg: Twist) -> None:
        with self._lock:
            self._incoming = msg
            self._last_cmd_time = time.monotonic()

    def _motion_allowed_locked(self) -> bool:
        return (
            not self._estop
            and time.monotonic() - self._last_scan_time < 0.25
            and self._front_m is not None
            and self._front_m >= 0.80
        )

    def _tick(self) -> None:
        with self._lock:
            if self._motion_allowed_locked() and time.monotonic() - self._last_cmd_time < 0.20:
                self._publisher.publish(self._incoming)
            else:
                self._publisher.publish(Twist())

    def safety_snapshot(self) -> dict[str, float | bool]:
        with self._lock:
            return {
                "estop": self._estop,
                "scan_age_s": time.monotonic() - self._last_scan_time,
                "front_m": self._front_m if self._front_m is not None else -1.0,
                "motion_allowed": self._motion_allowed_locked(),
            }

    def request_estop(self) -> None:
        """Chamar diretamente do endpoint/botão, sem passar por LLM ou LangGraph."""
        with self._lock:
            self._estop = True
            self._goal_epoch += 1
            handle = self._goal_handle
            self._nav_status = "cancel_requested" if handle is not None or self._nav_status == "pending" else "cancelled"
            self._publisher.publish(Twist())
        if handle is not None:
            handle.cancel_goal_async()  # nunca espera resultado no thread HTTP

    def reset_estop(self) -> bool:
        """Somente após confirmação humana explícita e inspeção do ambiente."""
        with self._lock:
            if self._nav_status in {"pending", "active", "cancel_requested"}:
                return False
            if self._front_m is None or self._front_m < 0.80:
                return False
            if time.monotonic() - self._last_scan_time >= 0.25:
                return False
            self._estop = False
            self._incoming = Twist()
            self._last_cmd_time = 0.0
            return True

    def dispatch_goal(self, pose: dict[str, float | str]) -> bool:
        with self._lock:
            if not self._motion_allowed_locked() or self._nav_status in {"pending", "active"}:
                return False
            if pose.get("frame_id") != MAP_FRAME or not all(
                math.isfinite(float(pose[k])) for k in ("x", "y", "yaw")
            ):
                return False
            if not self._nav.server_is_ready():
                return False
            epoch = self._goal_epoch
            goal = NavigateToPose.Goal()
            goal.pose.header.frame_id = MAP_FRAME
            goal.pose.header.stamp = self.get_clock().now().to_msg()
            goal.pose.pose.position.x = float(pose["x"])
            goal.pose.pose.position.y = float(pose["y"])
            yaw = float(pose["yaw"])
            goal.pose.pose.orientation.z = math.sin(yaw / 2)
            goal.pose.pose.orientation.w = math.cos(yaw / 2)
            self._nav_status = "pending"
            future = self._nav.send_goal_async(goal)
            future.add_done_callback(lambda completed: self._on_goal_response(completed, epoch))
            return True

    def _on_goal_response(self, future, epoch: int) -> None:
        try:
            handle = future.result()
        except Exception as exc:
            self.get_logger().error(f"Falha ao enviar meta Nav2: {exc}")
            with self._lock:
                self._nav_status = "failed"
            return
        with self._lock:
            if not handle.accepted:
                self._nav_status = "rejected"
                return
            self._goal_handle = handle
            handle.get_result_async().add_done_callback(self._on_result)
            if self._estop or epoch != self._goal_epoch:
                handle.cancel_goal_async()
                self._nav_status = "cancel_requested"
                return
            self._nav_status = "active"

    def _on_result(self, future) -> None:
        try:
            status = future.result().status
        except Exception as exc:
            self.get_logger().error(f"Falha no resultado Nav2: {exc}")
            status = GoalStatus.STATUS_ABORTED
        with self._lock:
            self._goal_handle = None
            self._nav_status = (
                "arrived" if status == GoalStatus.STATUS_SUCCEEDED
                else "cancelled" if status == GoalStatus.STATUS_CANCELED
                else "failed"
            )

    @property
    def nav_status(self) -> str:
        with self._lock:
            return self._nav_status


class SpatialSupervisor:
    def __init__(self, bridge: SafetyNavigationBridge) -> None:
        self.bridge = bridge
        self.policy = AccessibilityPolicy()
        self.llm = ChatOllama(model="llama3.1:8b", temperature=0)
        builder = StateGraph(SpatialMissionState)
        builder.add_node("IntentParser", self.intent_parser)
        builder.add_node("SafetyPolicyGuard", self.safety_guard)
        builder.add_node("TopologicalGoalPlanner", self.plan_goal)
        builder.add_node("HumanInTheLoopGate", self.approval_gate)
        builder.add_node("DispatchNav2", self.dispatch)
        builder.add_node("ExecutionMonitor", self.monitor)
        builder.add_conditional_edges(START, self.entry_route, {
            "parse": "IntentParser", "approve": "HumanInTheLoopGate",
            "monitor": "ExecutionMonitor",
        })
        builder.add_edge("IntentParser", "SafetyPolicyGuard")
        builder.add_conditional_edges("SafetyPolicyGuard", self.safety_route, {
            "plan": "TopologicalGoalPlanner", "end": END,
        })
        builder.add_edge("TopologicalGoalPlanner", "HumanInTheLoopGate")
        builder.add_conditional_edges("HumanInTheLoopGate", self.approval_route, {
            "dispatch": "DispatchNav2", "end": END,
        })
        builder.add_edge("DispatchNav2", END)
        builder.add_edge("ExecutionMonitor", END)
        self.graph = builder.compile()

    @staticmethod
    def entry_route(state: SpatialMissionState) -> str:
        if state.get("mission_status") == "awaiting_approval":
            return "approve"
        if state.get("mission_status") == "dispatched":
            return "monitor"
        return "parse"

    def intent_parser(self, state: SpatialMissionState) -> dict:
        # Passar APENAS o vocabulário de rótulos; o LLM não inventa coordenadas.
        vocabulary = sorted({tag for node in state["nodes"].values() for tag in node["labels"]})
        try:
            parsed = self.llm.with_structured_output(ParsedIntent).invoke([
                ("system", "Extraia rótulos do vocabulário do mapa que correspondem ao pedido. "
                           "Retorne lista vazia se não houver correspondência. "
                           "Passagens com degraus são sempre proibidas. "
                           f"Vocabulário: {vocabulary}"),
                ("human", state["user_text"]),
            ])
            tags = [tag for tag in parsed.semantic_tags if tag in vocabulary]
            return {"intent_tags": tags, "min_width_m": parsed.min_width_m,
                    "require_step_free": True,
                    "intent_history": state.get("intent_history", []) + [state["user_text"]]}
        except Exception as exc:
            return {"intent_tags": [], "mission_status": "blocked",
                    "reason": f"Falha na interpretação: {type(exc).__name__}"}

    def safety_guard(self, state: SpatialMissionState) -> dict:
        metrics = self.bridge.safety_snapshot()
        if metrics["estop"] or not metrics["motion_allowed"]:
            return {"mission_status": "blocked", "reason": "Segurança não liberada",
                    "safety_metrics": metrics}
        return {"mission_status": "received", "safety_metrics": metrics}

    @staticmethod
    def safety_route(state: SpatialMissionState) -> str:
        return "end" if state.get("mission_status") == "blocked" else "plan"

    def plan_goal(self, state: SpatialMissionState) -> dict:
        route = choose_accessible_goal(state, self.policy)
        if route is None:
            return {"mission_status": "blocked", "reason": "Nenhum destino acessível verificado"}
        return {"selected_node_id": route.node_id, "selected_route": route.node_ids,
                "goal_pose": route.goal_pose, "selected_graph_version": state["graph_version"],
                "approved": False, "mission_status": "awaiting_approval",
                "reason": f"Rota verificada de {route.cost_m:.1f} m"}

    @staticmethod
    def approval_gate(state: SpatialMissionState) -> dict:
        if state.get("mission_status") == "blocked":
            return {}
        if state.get("selected_graph_version") != state.get("graph_version"):
            return {"mission_status": "blocked", "approved": False,
                    "reason": "Grafo alterado; planejar e aprovar novamente"}
        if not state.get("approved", False):
            return {"mission_status": "awaiting_approval"}
        return {"mission_status": "ready"}

    @staticmethod
    def approval_route(state: SpatialMissionState) -> str:
        return "dispatch" if state.get("mission_status") == "ready" else "end"

    def dispatch(self, state: SpatialMissionState) -> dict:
        if self.bridge.safety_snapshot()["estop"]:
            return {"mission_status": "cancelled", "reason": "Parada de emergência ativa"}
        pose = state.get("goal_pose")
        if pose is None or not self.bridge.dispatch_goal(pose):
            return {"mission_status": "blocked", "reason": "Nav2 indisponível ou segurança bloqueada"}
        return {"mission_status": "dispatched"}

    def monitor(self, state: SpatialMissionState) -> dict:
        status = self.bridge.nav_status
        if status in {"arrived", "cancelled", "failed"}:
            return {"mission_status": status}
        return {"mission_status": "dispatched"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Gateway de segurança e demonstração de missão")
    parser.add_argument("--graph", help="JSON com nodes, edges, graph_version e start_node_id curados")
    parser.add_argument("--intent", help="Pedido em linguagem natural para demonstrar o planejamento")
    args = parser.parse_args()
    rclpy.init()
    bridge = SafetyNavigationBridge()
    executor = rclpy.executors.MultiThreadedExecutor(num_threads=2)
    executor.add_node(bridge)
    spin_thread = threading.Thread(target=executor.spin, daemon=True)
    spin_thread.start()
    try:
        if args.graph and args.intent:
            with open(args.graph, encoding="utf-8") as source:
                graph_data = json.load(source)
            supervisor = SpatialSupervisor(bridge)
            state: SpatialMissionState = {
                "mission_id": "cli-demo", "user_text": args.intent,
                "nodes": graph_data["nodes"], "edges": graph_data["edges"],
                "graph_version": graph_data["graph_version"],
                "start_node_id": graph_data["start_node_id"],
                "mission_status": "received", "approved": False,
            }
            state = supervisor.graph.invoke(state)
            print(json.dumps({k: state.get(k) for k in
                              ("mission_status", "selected_node_id", "selected_route",
                               "goal_pose", "reason")}, ensure_ascii=False))
            if state.get("mission_status") == "awaiting_approval":
                if input("Aprovar meta? Digite SIM: ").strip() == "SIM":
                    state = supervisor.graph.invoke({**state, "approved": True})
                    print(f"Estado da missão: {state['mission_status']}")
            while rclpy.ok() and state.get("mission_status") == "dispatched":
                time.sleep(0.2)
                state = supervisor.graph.invoke(state)
            print(f"Estado final: {state.get('mission_status')}")
        else:
            print("Gateway ativo. Passe --graph e --intent para demonstrar missão.")
            spin_thread.join()
    except KeyboardInterrupt:
        bridge.request_estop()
    finally:
        executor.shutdown()
        bridge.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
