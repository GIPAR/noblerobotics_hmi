"""Read-only cognitive & safety explainability synthesizer (Innovation 3).

`build_cognitive_explain` is a pure function with zero side effects, zero ROS
writes, zero LLM/VLM calls, and zero secret/image leakage. Safety invariants
remain strictly independent of language and visual models.
"""
from collections import deque
import json
import math
import threading
import time
import uuid
from typing import Any


AUTHORITY_BOUNDARY_STATEMENT_PT = (
    "A segurança cinemática, a parada de emergência, os limites de velocidade, "
    "o LiDAR/costmap do Nav2 e o escritor final (SafetyNavigationBridge) operam de "
    "forma estritamente independente do LLM/VLM e falham de modo seguro (fail-closed)."
)

DEFAULT_HANDLE_VIEWS_REQUIRED = 3
DEFAULT_HANDLE_FRESHNESS_WINDOW_S = 120.0
_SEVERITY_RANK = {"critical": 0, "warning": 1, "info": 2}
_CLEAR_BRIDGE_STATUSES = frozenset({
    "clear", "ok", "online", "ready", "assisted_pull", "idle",
    "assistance_complete", "assistance_waiting",
})
_EXTENDED_HANDLE_FRESHNESS_BASES = frozenset({
    "active_mission_drift_bounded", "chain_of_custody",
})
_REDACTED_KEYS = frozenset({
    "password", "passwd", "secret", "token", "cookie", "authorization",
    "image", "image_b64", "thumbnail", "jpeg", "frames", "points", "cloud",
})
_REDACTED_KEY_SUBSTRINGS = (
    "password", "passwd", "secret", "credential", "authorization",
    "api_key", "cookie", "consent_token", "mission_token",
)


def _is_redacted_key(key: str) -> bool:
    low = key.casefold()
    return low in _REDACTED_KEYS or any(sub in low for sub in _REDACTED_KEY_SUBSTRINGS)


def _finite_float(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
        return float(value)
    return None


def _nonneg_int(value: Any, default: int = 0) -> int:
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    return default


def _safe_scalar_dict(raw: Any, *, max_items: int = 16) -> dict[str, Any]:
    if not isinstance(raw, dict):
        return {}
    out: dict[str, Any] = {}
    for key, val in raw.items():
        if len(out) >= max_items:
            break
        k = str(key)
        if _is_redacted_key(k) or k.startswith("_"):
            continue
        if val is None or isinstance(val, bool):
            out[k] = val
        elif isinstance(val, int):
            out[k] = val
        elif isinstance(val, float):
            if math.isfinite(val):
                out[k] = round(val, 4)
        elif isinstance(val, str):
            out[k] = val[:240]
        elif isinstance(val, (list, tuple)) and len(val) <= 8:
            items = []
            for item in val:
                if item is None or isinstance(item, (bool, int)):
                    items.append(item)
                elif isinstance(item, float) and math.isfinite(item):
                    items.append(round(item, 4))
                elif isinstance(item, str):
                    items.append(item[:80])
            out[k] = items
    return out


def _make_veto(
    *,
    source: str,
    code: str,
    reason_pt: str,
    remediation_pt: str,
    severity: str,
    measured_evidence: dict[str, Any] | None = None,
) -> dict[str, Any]:
    sev = severity if severity in _SEVERITY_RANK else "warning"
    return {
        "source": source,
        "code": code,
        "reason_pt": reason_pt,
        "remediation_pt": remediation_pt,
        "severity": sev,
        "measured_evidence": _safe_scalar_dict(measured_evidence or {}),
    }


def _extract_handle_inspection(
    state_snapshot: dict[str, Any],
    manual_pull: dict[str, Any] | None,
) -> dict[str, Any]:
    """Assemble grounded handle multi-view & freshness telemetry without side effects."""
    mapping = state_snapshot.get("mapping") if isinstance(state_snapshot.get("mapping"), dict) else {}
    mapping_status = mapping.get("status") if isinstance(mapping.get("status"), dict) else {}
    raw = (
        state_snapshot.get("handle_inspection")
        or state_snapshot.get("handle_observation")
        or mapping_status.get("handle_observation")
        or {}
    )
    if not isinstance(raw, dict):
        raw = {}

    door_id = raw.get("door_id") if isinstance(raw.get("door_id"), str) else None
    views_required = _nonneg_int(raw.get("views_required"), DEFAULT_HANDLE_VIEWS_REQUIRED) or DEFAULT_HANDLE_VIEWS_REQUIRED
    views_confirmed = _nonneg_int(raw.get("views_confirmed", raw.get("multi_view_count")), 0)
    freshness_basis = raw.get("freshness_basis")
    freshness_window_s = _finite_float(raw.get("freshness_window_s"))
    if freshness_window_s is None or freshness_window_s <= 0:
        freshness_window_s = (
            240.0 if freshness_basis in _EXTENDED_HANDLE_FRESHNESS_BASES
            else DEFAULT_HANDLE_FRESHNESS_WINDOW_S
        )
    oldest_age = _finite_float(raw.get("oldest_view_age_s"))
    view_ages = raw.get("view_ages_s")
    if oldest_age is None and isinstance(view_ages, (list, tuple)):
        finite_ages = [a for a in (_finite_float(v) for v in view_ages) if a is not None and a >= 0]
        if finite_ages:
            oldest_age = max(finite_ages)
            if views_confirmed == 0:
                views_confirmed = len(finite_ages)

    # Also inspect closed_doors list in state_snapshot or mapping if handle fields live there.
    closed_doors = state_snapshot.get("closed_doors") or mapping.get("closed_doors") or []
    if isinstance(closed_doors, list) and (door_id is None or (views_confirmed == 0 and oldest_age is None)):
        for door in closed_doors:
            if not isinstance(door, dict):
                continue
            if door_id and door.get("id") != door_id:
                continue
            handle = door.get("handle")
            if isinstance(handle, dict):
                door_id = door_id or (door.get("id") if isinstance(door.get("id"), str) else None)
                if views_confirmed == 0:
                    views_confirmed = _nonneg_int(handle.get("multi_view_count"), 0)
                if oldest_age is None:
                    oldest_age = _finite_float(handle.get("oldest_view_age_s", handle.get("visual_age_s")))
                if freshness_basis is None and isinstance(handle.get("freshness_basis"), str):
                    freshness_basis = handle.get("freshness_basis")
                if freshness_window_s == DEFAULT_HANDLE_FRESHNESS_WINDOW_S and handle.get("freshness_basis") in _EXTENDED_HANDLE_FRESHNESS_BASES:
                    freshness_window_s = 240.0
                break

    remaining = _finite_float(raw.get("remaining_freshness_s"))
    if remaining is None and oldest_age is not None:
        remaining = round(max(0.0, freshness_window_s - oldest_age), 2)
    elif remaining is not None:
        remaining = round(max(0.0, remaining), 2)

    stage = str(raw.get("stage") or raw.get("state") or "idle")
    active = bool(raw.get("active")) or stage not in {"idle", "none", "completed", ""}
    if manual_pull and manual_pull.get("active"):
        active = True
        door_id = door_id or manual_pull.get("door_id")
        if manual_pull.get("stage"):
            stage = str(manual_pull["stage"])
    elif active and stage in {"idle", ""}:
        if remaining is not None and remaining <= 0.0:
            stage = "expired"
        elif views_confirmed >= views_required:
            stage = "views_ready"
        else:
            stage = "gathering_views"
    elif not active and views_confirmed > 0:
        active = True
        if remaining is not None and remaining <= 0.0:
            stage = "expired"
        elif views_confirmed >= views_required:
            stage = "views_ready"
        else:
            stage = "gathering_views"

    return {
        "active": active,
        "door_id": door_id,
        "views_confirmed": views_confirmed,
        "views_required": views_required,
        "oldest_view_age_s": round(oldest_age, 2) if oldest_age is not None else None,
        "remaining_freshness_s": remaining,
        "freshness_window_s": round(freshness_window_s, 1),
        "freshness_basis": freshness_basis,
        "stage": stage,
    }


def _extract_langgraph_trace(
    state_snapshot: dict[str, Any],
    orchestration_snapshot: dict[str, Any] | None,
) -> dict[str, Any]:
    decision = state_snapshot.get("decision") if isinstance(state_snapshot.get("decision"), dict) else {}
    active_intent = decision.get("action_type") if isinstance(decision.get("action_type"), str) else None
    intent_source = decision.get("intent_source") if isinstance(decision.get("intent_source"), str) else None
    latency_ms = _finite_float(decision.get("intent_latency_ms"))
    binary_routing = _safe_scalar_dict(decision.get("binary_routing")) or None
    llm_telemetry = _safe_scalar_dict(decision.get("llm_telemetry")) or None

    if intent_source in {"ollama", "antigravity", "deterministic"}:
        provider = intent_source
    elif intent_source == "rejected":
        provider = "ollama" if (binary_routing or llm_telemetry) else "none"
    else:
        provider = "none"

    latest_nodes: list[dict[str, Any]] = []
    if isinstance(orchestration_snapshot, dict):
        events = orchestration_snapshot.get("events")
        if isinstance(events, list):
            for event in events[-10:]:
                if not isinstance(event, dict):
                    continue
                latest_nodes.append({
                    "graph": str(event.get("graph", "commands")),
                    "node": str(event.get("node", "")),
                    "status": str(event.get("status", "")),
                    "duration_s": _finite_float(event.get("duration_s")),
                })
    if not latest_nodes:
        history = state_snapshot.get("state_history")
        if isinstance(history, list):
            for item in history[-10:]:
                if isinstance(item, dict):
                    latest_nodes.append({
                        "graph": "commands",
                        "node": str(item.get("node", item.get("state", ""))),
                        "status": "completed",
                        "duration_s": None,
                    })

    active_node = str(state_snapshot.get("active_state_node") or "IDLE")
    return {
        "active_node": active_node,
        "latest_nodes": latest_nodes,
        "active_intent": active_intent,
        "intent_source": intent_source,
        "provider": provider,
        "latency_ms": round(latency_ms, 2) if latency_ms is not None else None,
        "binary_routing": binary_routing,
        "llm_telemetry": llm_telemetry,
    }


def _collect_vetoes(
    state_snapshot: dict[str, Any],
    manual_pull: dict[str, Any] | None,
    handle_inspection: dict[str, Any],
) -> list[dict[str, Any]]:
    vetoes: list[dict[str, Any]] = []
    seen_codes: set[str] = set()

    def add(veto: dict[str, Any]) -> None:
        if veto["code"] not in seen_codes:
            seen_codes.add(veto["code"])
            vetoes.append(veto)

    stop_latched = state_snapshot.get("stop_latched") is True
    safety_reason = str(state_snapshot.get("safety_reason") or "").strip()

    # 1. Emergency stop latch
    if stop_latched:
        add(_make_veto(
            source="estop",
            code="estop_latched",
            reason_pt="Parada de emergência ativa; todo comando de tração permanece bloqueado.",
            remediation_pt="Confirme que o entorno está livre e use 'Liberar controle' antes de retomar o movimento.",
            severity="critical",
            measured_evidence={"stop_latched": True, "motion_epoch": state_snapshot.get("motion_epoch")},
        ))

    # 2. Safety bridge status / staleness / interlocks
    bridge = state_snapshot.get("safety_bridge") if isinstance(state_snapshot.get("safety_bridge"), dict) else {}
    bridge_status = str(bridge.get("status") or "").strip()
    bridge_age = _finite_float(bridge.get("age_s"))
    bridge_enabled = bridge.get("enabled")
    if bridge:
        if bridge_age is not None and bridge_age > 0.5:
            add(_make_veto(
                source="safety_bridge",
                code="bridge_stale",
                reason_pt=f"O retorno do SafetyNavigationBridge está desatualizado ({bridge_age:.2f} s).",
                remediation_pt="Aguarde a reconexão do nó de segurança independente antes de liberar movimento.",
                severity="critical",
                measured_evidence={"bridge_age_s": bridge_age, "bridge_status": bridge_status or "unknown"},
            ))
        if bridge_status and bridge_status.casefold() not in _CLEAR_BRIDGE_STATUSES:
            lower_status = bridge_status.casefold()
            if "odom" in lower_status or "tf" in lower_status:
                add(_make_veto(
                    source="odometry_tf",
                    code="odom_tf_watchdog",
                    reason_pt=f"SafetyNavigationBridge vetou tração por odometria ou TF ausente/antigo ({bridge_status}).",
                    remediation_pt="Aguarde leituras recentes de odometria e TF antes de enviar movimento.",
                    severity="critical",
                    measured_evidence={"bridge_status": bridge_status, "bridge_age_s": bridge_age},
                ))
            elif "arm" in lower_status:
                add(_make_veto(
                    source="safety_bridge",
                    code="arm_interlock",
                    reason_pt=f"Intertravamento do braço ativo ({bridge_status}); condução normal bloqueada.",
                    remediation_pt="Recolha o braço até a posição segura confirmada pelos sensores de junta.",
                    severity="critical",
                    measured_evidence={"bridge_status": bridge_status},
                ))
            elif "estop" in lower_status:
                if not stop_latched:
                    add(_make_veto(
                        source="safety_bridge",
                        code="bridge_estop",
                        reason_pt="SafetyNavigationBridge mantém parada travada de forma independente.",
                        remediation_pt="Use 'Liberar controle' e aguarde o reconhecimento do bridge de segurança.",
                        severity="critical",
                        measured_evidence={"bridge_status": bridge_status, "bridge_epoch": bridge.get("epoch")},
                    ))
            else:
                add(_make_veto(
                    source="safety_bridge",
                    code=f"bridge_{lower_status[:40]}",
                    reason_pt=f"SafetyNavigationBridge bloqueou comandos de velocidade ({bridge_status}).",
                    remediation_pt="Verifique sensores, watchdog de segurança e liberação de controle.",
                    severity="critical",
                    measured_evidence={"bridge_status": bridge_status, "bridge_age_s": bridge_age, "enabled": bridge_enabled},
                ))
        elif bridge_enabled is False and not stop_latched:
            add(_make_veto(
                source="safety_bridge",
                code="bridge_disabled",
                reason_pt="SafetyNavigationBridge ainda não confirmou a liberação de controle para a época atual.",
                remediation_pt="Aguarde o ACK do bridge de segurança ou acione 'Liberar controle' novamente.",
                severity="warning",
                measured_evidence={"bridge_enabled": False, "bridge_epoch": bridge.get("epoch"), "motion_epoch": state_snapshot.get("motion_epoch")},
            ))

    # 3. LiDAR scan staleness & TF / odometry staleness
    scan_ages = state_snapshot.get("safety_scan_ages_s")
    if isinstance(scan_ages, dict):
        for side, label in (("front", "frontal"), ("rear", "traseiro")):
            if side not in scan_ages:
                continue
            age = _finite_float(scan_ages.get(side))
            if age is None or age > 0.5:
                age_txt = f"{age:.2f} s" if age is not None else "sem leitura"
                add(_make_veto(
                    source="lidar",
                    code=f"lidar_{side}_stale",
                    reason_pt=f"LiDAR {label} sem leitura recente ({age_txt}); movimento bloqueado por segurança.",
                    remediation_pt=f"Aguarde atualização do LiDAR {label} (< 0,5 s) antes de mover a cadeira.",
                    severity="critical",
                    measured_evidence={f"{side}_scan_age_s": age},
                ))

    odom_age = _finite_float(state_snapshot.get("odom_age_s"))
    tf_age = _finite_float(state_snapshot.get("tf_age_s"))
    mapping = state_snapshot.get("mapping") if isinstance(state_snapshot.get("mapping"), dict) else {}
    persistence = mapping.get("persistence") if isinstance(mapping.get("persistence"), dict) else {}
    localization = str(state_snapshot.get("localization") or persistence.get("localization") or "")
    if (odom_age is not None and odom_age > 0.5) or (tf_age is not None and tf_age > 1.0):
        add(_make_veto(
            source="odometry_tf",
            code="odom_tf_stale",
            reason_pt="Odometria ou transformação TF está desatualizada; navegação e tração foram vetadas.",
            remediation_pt="Aguarde a normalização de odometria e TF antes de iniciar novo deslocamento.",
            severity="critical",
            measured_evidence={"odom_age_s": odom_age, "tf_age_s": tf_age},
        ))
    if localization == "awaiting_slam_relocalization":
        add(_make_veto(
            source="odometry_tf",
            code="awaiting_relocalization",
            reason_pt="O mapa salvo aguarda relocalização SLAM; destinos métricos estão bloqueados.",
            remediation_pt="Aguarde o SLAM confirmar a localização atual no mapa antes de navegar.",
            severity="warning",
            measured_evidence={"localization": localization},
        ))

    # 4. Obstacle detection (frontal LiDAR or safety_reason)
    laser = state_snapshot.get("laser") if isinstance(state_snapshot.get("laser"), dict) else {}
    front_dist = _finite_float(laser.get("front"))
    obstacle_in_reason = any(tok in safety_reason.casefold() for tok in ("obstáculo", "obstaculo", "frenagem", "colis"))
    if (front_dist is not None and front_dist < 0.80) or obstacle_in_reason:
        dist_txt = f" a {front_dist:.2f} m" if front_dist is not None else ""
        add(_make_veto(
            source="lidar",
            code="frontal_obstacle",
            reason_pt=f"Obstáculo frontal detectado pelo LiDAR{dist_txt}; avanço direto bloqueado.",
            remediation_pt="Recue devagar, gire para desviar ou confirme um contorno pelo Nav2 quando oferecido.",
            severity="critical" if (front_dist is not None and front_dist < 0.50) or obstacle_in_reason else "warning",
            measured_evidence={"lidar_front_m": front_dist, "safety_reason": safety_reason[:160]},
        ))

    # 5. Door blocked / clearance veto
    navigation = state_snapshot.get("navigation") if isinstance(state_snapshot.get("navigation"), dict) else {}
    nav_events = navigation.get("events") if isinstance(navigation.get("events"), list) else []
    door_blocked_event = next(
        (ev for ev in reversed(nav_events) if isinstance(ev, dict) and ev.get("event") == "EVENT_DOOR_CLEARANCE_BLOCKED"),
        None,
    )
    door_clearance = state_snapshot.get("door_clearance") if isinstance(state_snapshot.get("door_clearance"), dict) else None
    if door_blocked_event or (door_clearance and door_clearance.get("blocked")):
        add(_make_veto(
            source="door_crossing",
            code="door_blocked",
            reason_pt="A travessia da porta foi vetada por falta de folga confirmada ou superfície obstruindo o vão.",
            remediation_pt="Reobserve a porta de um ângulo livre ou utilize a assistência de abertura antes de atravessar.",
            severity="warning",
            measured_evidence=_safe_scalar_dict(door_blocked_event or door_clearance or {}),
        ))

    # 6. Handle multi-view inspection incomplete / expired
    if handle_inspection["active"]:
        rem = handle_inspection["remaining_freshness_s"]
        confirmed = handle_inspection["views_confirmed"]
        required = handle_inspection["views_required"]
        stage = handle_inspection["stage"]
        if stage == "expired" or (rem is not None and rem <= 0.0):
            add(_make_veto(
                source="handle_inspection",
                code="handle_views_expired",
                reason_pt="As vistas do puxador expiraram; não é permitido aproximar usando medição vencida.",
                remediation_pt="Solicite uma nova observação da porta para renovar as vistas do puxador.",
                severity="warning",
                measured_evidence={
                    "door_id": handle_inspection["door_id"],
                    "views_confirmed": confirmed,
                    "views_required": required,
                    "oldest_view_age_s": handle_inspection["oldest_view_age_s"],
                },
            ))
        elif stage in {"gathering_views", "viewpoint", "capture_queued", "analyzing", "awaiting_retry"} and confirmed < required:
            add(_make_veto(
                source="handle_inspection",
                code="handle_views_incomplete",
                reason_pt=f"Puxador medido em {confirmed}/{required} vistas independentes; aproximação final ainda bloqueada.",
                remediation_pt="Aguarde a coleta das vistas restantes ou solicite outra posição de inspeção.",
                severity="info",
                measured_evidence={
                    "door_id": handle_inspection["door_id"],
                    "views_confirmed": confirmed,
                    "views_required": required,
                    "remaining_freshness_s": rem,
                },
            ))

    # 7. Grip preflight & manual pull faults / consent gates
    preflight = state_snapshot.get("handle_preflight")
    if isinstance(preflight, dict):
        pf_status = str(preflight.get("status") or "").casefold()
        pf_surface = _nonneg_int(preflight.get("surface_samples"), 0)
        pf_unknown = _nonneg_int(preflight.get("unknown_samples"), 0)
        if pf_status in {"blocked", "vetoed", "occupied", "inconclusive", "failed"} or pf_surface > 0 or pf_unknown > 0:
            add(_make_veto(
                source="grip_preflight",
                code="grip_preflight_blocked",
                reason_pt=(
                    f"Pré-verificação da pegada vetou o trajeto da mão "
                    f"(superfície={pf_surface}, desconhecido={pf_unknown})."
                ),
                remediation_pt="Reobserve o entorno da mão em outro ângulo ou peça auxílio humano para abrir a porta.",
                severity="warning",
                measured_evidence={
                    "status": pf_status or "blocked",
                    "surface_samples": pf_surface,
                    "unknown_samples": pf_unknown,
                    "reason": preflight.get("reason"),
                },
            ))

    if isinstance(manual_pull, dict):
        mp_stage = str(manual_pull.get("stage") or "idle")
        mp_fault = manual_pull.get("feedback_fault")
        arm_reason = manual_pull.get("arm_interlock_reason")
        if arm_reason:
            add(_make_veto(
                source="manual_pull",
                code="arm_interlock",
                reason_pt=f"Intertravamento do braço ativo ({arm_reason}); condução normal bloqueada.",
                remediation_pt="Conclua a soltura e confirme o recolhimento completo do braço pelos sensores.",
                severity="critical",
                measured_evidence={"arm_interlock_reason": arm_reason, "stage": mp_stage},
            ))
        if mp_stage == "interrupted" or mp_fault:
            detail = str(manual_pull.get("detail") or "Falha de pegada, força ou limite de segurança.")
            add(_make_veto(
                source="manual_pull",
                code="manual_pull_fault",
                reason_pt=f"Tração assistida interrompida pelos sensores: {detail}",
                remediation_pt="Mantenha a cadeira parada e solicite a soltura e o recolhimento do braço.",
                severity="critical",
                measured_evidence={
                    "stage": mp_stage,
                    "force_n": manual_pull.get("force_n"),
                    "torque_nm": manual_pull.get("torque_nm"),
                    "grip_confirmed": manual_pull.get("grip_confirmed"),
                    "violations": mp_fault.get("violations") if isinstance(mp_fault, dict) else None,
                },
            ))
        elif mp_stage == "awaiting_grip":
            add(_make_veto(
                source="manual_pull",
                code="awaiting_grip_confirmation",
                reason_pt="A cadeira permanece parada aguardando confirmação da pegada pelos sensores e pela pessoa.",
                remediation_pt="Segure o puxador com firmeza e confirme na conversa para avançar à autorização.",
                severity="info",
                measured_evidence={"stage": mp_stage, "grip_confirmed": manual_pull.get("grip_confirmed")},
            ))
        elif mp_stage == "awaiting_consent":
            add(_make_veto(
                source="manual_pull",
                code="awaiting_pull_consent",
                reason_pt="Pegada confirmada; tração bloqueada até autorização explícita separada para este trecho.",
                remediation_pt="Autorize explicitamente o trecho curto de tração (ou cancele) para prosseguir.",
                severity="info",
                measured_evidence={"stage": mp_stage, "distance_m": manual_pull.get("distance_m")},
            ))

    # 8. Table knee clearance veto
    table_clearance = (
        state_snapshot.get("table_knee_clearance")
        or (state_snapshot.get("table_arrival") or {}).get("last_clearance")
        or {}
    )
    knee_event = next(
        (ev for ev in reversed(nav_events)
         if isinstance(ev, dict) and ev.get("event") in {"EVENT_TABLE_KNEE_BLOCKED", "EVENT_TABLE_KNEE_INCONCLUSIVE"}),
        None,
    )
    decision = state_snapshot.get("decision") if isinstance(state_snapshot.get("decision"), dict) else {}
    knee_status = str(table_clearance.get("status") or "").casefold() if isinstance(table_clearance, dict) else ""
    if (knee_status == "occupied"
            or (knee_event and knee_event.get("event") == "EVENT_TABLE_KNEE_BLOCKED")
            or safety_reason == "table_knee_occupied"):
        add(_make_veto(
            source="table_knee",
            code="table_knee_occupied",
            reason_pt="Volume sob a borda da mesa obstruído no espaço para os joelhos; entrada vetada.",
            remediation_pt="Escolha ou aguarde a tentativa em outra borda livre da mesa.",
            severity="warning",
            measured_evidence=_safe_scalar_dict(table_clearance if isinstance(table_clearance, dict) else (knee_event or {})),
        ))
    elif knee_event and knee_event.get("event") == "EVENT_TABLE_KNEE_INCONCLUSIVE":
        add(_make_veto(
            source="table_knee",
            code="table_knee_inconclusive",
            reason_pt="A leitura de profundidade sob a mesa ainda é inconclusiva para confirmar espaço livre para os joelhos.",
            remediation_pt="Reobserve a mesa de outro ângulo ou tente outra borda observada.",
            severity="info",
            measured_evidence=_safe_scalar_dict(knee_event),
        ))

    # 9. Intent router rejection
    intent_error = str(decision.get("intent_error") or "").strip()
    if decision.get("intent_source") == "rejected" or intent_error:
        add(_make_veto(
            source="intent_router",
            code="intent_rejected",
            reason_pt=intent_error or "A última solicitação foi recusada pela validação tipada; nenhum movimento foi enviado.",
            remediation_pt="Reformule o pedido especificando direção, distância ou alvo observado.",
            severity="info",
            measured_evidence={"action_type": decision.get("action_type"), "intent_source": decision.get("intent_source")},
        ))

    vetoes.sort(key=lambda item: _SEVERITY_RANK.get(item["severity"], 9))
    return vetoes


def _build_summary_pt(
    status: str,
    vetoes: list[dict[str, Any]],
    handle_inspection: dict[str, Any],
    langgraph_trace: dict[str, Any],
    state_snapshot: dict[str, Any],
) -> str:
    if status != "online":
        return "NARA está offline; aguardando conexão com o nó ROS 2 e os sensores."
    severe = [v for v in vetoes if v["severity"] in {"critical", "warning"}]
    if severe:
        top = severe[0]
        extra = f" (+{len(severe) - 1} outro(s) bloqueio(s) ativo(s))" if len(severe) > 1 else ""
        return f"{top['reason_pt']}{extra} {top['remediation_pt']}"
    if handle_inspection["active"]:
        stage = handle_inspection["stage"]
        if stage in {"awaiting_grip", "awaiting_consent", "pulling", "complete"}:
            return (
                f"Assistência manual de porta ativa na etapa '{stage}', sob supervisão "
                "independente de pegada, força e consentimento separado."
            )
        return (
            f"Inspeção do puxador ativa ({handle_inspection['views_confirmed']}/"
            f"{handle_inspection['views_required']} vistas confirmadas, estágio '{stage}')."
        )
    route_mission = state_snapshot.get("route_mission")
    if isinstance(route_mission, dict) and route_mission.get("status") == "running":
        return (
            f"Missão de corredor em andamento (estágio '{route_mission.get('stage', 'running')}', "
            f"{route_mission.get('observed', 0)} porta(s) observada(s))."
        )
    if state_snapshot.get("is_exploring"):
        return "Exploração autônoma em andamento sob supervisão geométrica do Nav2 e LiDAR."
    if vetoes:
        top = vetoes[0]
        return f"{top['reason_pt']} {top['remediation_pt']}"
    intent = langgraph_trace.get("active_intent")
    if intent:
        return (
            f"NARA operacional (última intenção: '{intent}', nó '{langgraph_trace['active_node']}'), "
            "sem bloqueios de segurança ativos."
        )
    return "NARA pronta e em modo de espera, com supervisão de segurança independente ativa."


def build_cognitive_explain(
    state_snapshot: dict[str, Any] | None,
    orchestration_snapshot: dict[str, Any] | None = None,
    manual_pull_snapshot: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a pure, side-effect-free grounded Portuguese + JSON cognitive explanation.

    Safe to mount directly on `GET /api/cognitive/explain`: never mutates inputs,
    never performs I/O or ROS/LLM calls, and strips secrets/images.
    """
    state = state_snapshot if isinstance(state_snapshot, dict) else {}
    status = str(state.get("status") or ("offline" if not state else "online"))
    pull = manual_pull_snapshot if isinstance(manual_pull_snapshot, dict) else (
        state.get("manual_pull") if isinstance(state.get("manual_pull"), dict) else None
    )

    handle_inspection = _extract_handle_inspection(state, pull)
    langgraph_trace = _extract_langgraph_trace(state, orchestration_snapshot)
    active_vetoes = [] if status != "online" else _collect_vetoes(state, pull, handle_inspection)
    summary_pt = _build_summary_pt(status, active_vetoes, handle_inspection, langgraph_trace, state)

    return {
        "status": status,
        "summary_pt": summary_pt,
        "active_vetoes": active_vetoes,
        "handle_inspection": handle_inspection,
        "langgraph_trace": langgraph_trace,
        "authority_boundary": {
            "independent_safety_invariant": True,
            "llm_can_command_velocity": False,
            "llm_can_bypass_estop": False,
            "statement_pt": AUTHORITY_BOUNDARY_STATEMENT_PT,
        },
    }


class ExplainabilityLedger:
    """Optional bounded, thread-safe read-only timeline of safety/cognitive records."""

    VALID_LAYERS = frozenset({
        "intent_router",
        "cognitive_guard",
        "perception_gate",
        "nav2_clearance",
        "grip_preflight",
        "manual_pull_supervisor",
        "safety_bridge",
    })

    def __init__(self, *, maxlen: int = 128, clock=time.monotonic):
        self.clock = clock
        self.lock = threading.RLock()
        self.records: deque[dict[str, Any]] = deque(maxlen=max(1, int(maxlen)))

    def record(
        self,
        *,
        layer: str,
        verdict: str,
        veto_code: str | None = None,
        human_explanation_pt: str = "",
        measured_evidence: dict[str, Any] | None = None,
        motion_epoch: int | None = None,
        navigation_token: int | None = None,
        map_id: str | None = None,
        generation: int | None = None,
    ) -> dict[str, Any]:
        entry = {
            "trace_id": uuid.uuid4().hex[:12],
            "timestamp_s": round(time.time(), 3),
            "monotonic_s": round(float(self.clock()), 3),
            "motion_epoch": motion_epoch,
            "navigation_token": navigation_token,
            "map_id": map_id,
            "generation": generation,
            "layer": layer if layer in self.VALID_LAYERS else "cognitive_guard",
            "verdict": str(verdict)[:40],
            "veto_code": str(veto_code)[:64] if veto_code else None,
            "human_explanation_pt": str(human_explanation_pt)[:320],
            "measured_evidence": _safe_scalar_dict(measured_evidence or {}),
        }
        with self.lock:
            self.records.append(entry)
        return dict(entry)

    def snapshot(self, *, layer: str | None = None, limit: int = 20) -> list[dict[str, Any]]:
        with self.lock:
            items = list(self.records)
        if layer:
            items = [item for item in items if item["layer"] == layer]
        return [dict(item) for item in items[-max(1, int(limit)):]]

    def export_jsonl(self, *, layer: str | None = None) -> str:
        items = self.snapshot(layer=layer, limit=len(self.records) or 1)
        return "\n".join(json.dumps(item, ensure_ascii=False) for item in items)
