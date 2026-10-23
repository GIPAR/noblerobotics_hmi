"""Typed intent parsing without ROS imports or actuator access (ADR-004).

Ollama constrains generation with RobotAction's JSON schema. Pydantic still
validates the response; network/model failures become a typed, nonmoving refusal.
Safety-critical keywords and simple linear instructions never wait for Ollama.
"""
from dataclasses import dataclass
import json
import re
import unicodedata
from typing import Literal

import requests
from pydantic import ValidationError

from backend.agent.state import RobotAction
from backend.agent.units import linear_distance


@dataclass(frozen=True)
class ParsedIntent:
    action: RobotAction
    source: Literal["deterministic", "ollama", "rejected"]
    error: str = ""


def normalize(text: str) -> str:
    return " ".join("".join(
        char for char in unicodedata.normalize("NFD", text.casefold())
        if unicodedata.category(char) != "Mn"
    ).split())


STOP = re.compile(r"\b(?:pare|parar|frear|freie|freia|socorro|emergencia|stop)\b")
LINEAR = re.compile(
    r"^(?:(?:nara|por favor|por gentileza)[,!: ]+)*"
    r"(?P<verb>ande|andar|avance|avancar|recue|recuar|volte|voltar|mova(?:-se)?|mover)\b"
    r"(?P<rest>.*?)[.!?]*$"
)
MEASURE = re.compile(r"\b(?:metr\w*|centimetr\w*)\b|(?<=\d)\s*(?:cm|m)\b")
BACKWARD = re.compile(r"\b(?:tras|retaguarda|re)\b")
FORWARD = re.compile(r"\bfrente\b")
REVERSE_VERB = re.compile(r"\b(?:recue|recuar|volte|voltar|retroceda|retroceder)\b")
LINEAR_CUE = re.compile(r"\b(?:ande|andar|avance|avancar|recue|recuar|volte|voltar|retroceda|retroceder|mova|mover|siga|seguir|frente|tras)\b")
COMPOUND = re.compile(r"\b(?:e|depois|entao|seguida|vire|gire)\b|;")
NEGATION = re.compile(r"\b(?:nao|nunca|jamais|nem)\b")


def refusal(message: str) -> ParsedIntent:
    # 'chat' cannot reach a motion node. intent_error tells response generation
    # to use this message directly, without another fallible LLM call.
    return ParsedIntent(
        RobotAction(action_type="chat", explanation=message), "rejected", message
    )


def linear_action(text: str, direction: str) -> ParsedIntent:
    if NEGATION.search(text):
        return refusal("A instrução nega um movimento. Nenhum movimento foi autorizado.")
    if (COMPOUND.search(text) or re.search(r"\b(?:esquerda|direita|ate)\b", text)
            or (BACKWARD.search(text) and FORWARD.search(text))):
        return refusal("Envie um movimento por vez, com uma única direção e distância.")
    try:
        distance = linear_distance(text)
    except ValueError as exc:
        return refusal(str(exc))
    label = "frente" if direction == "forward" else "trás"
    return ParsedIntent(RobotAction(
        action_type=direction, distance_m=distance,
        explanation=f"Solicitar {distance:g} m para {label}, sujeito à validação de segurança."
    ), "deterministic")


def quick_intent(text: str) -> ParsedIntent | None:
    """Conservative stop priority; word boundaries do not match 'parede'."""
    if STOP.search(text):
        return ParsedIntent(RobotAction(
            action_type="stop", explanation="Solicitar parada imediata da cadeira."
        ), "deterministic")
    match = LINEAR.fullmatch(text)
    if match is None:
        return None
    rest = match["rest"].strip(" ,.!?")
    # A destination such as 'ande até a porta' belongs to semantic planning,
    # rather than silently becoming a default one-metre manual movement.
    if not MEASURE.search(rest) and rest not in {
        "", "para frente", "para a frente", "em frente", "para tras", "para a tras", "de re"
    } and not re.search(r"\d", rest):
        return None
    direction = "backward" if match["verb"] in {"recue", "recuar", "volte", "voltar"} or BACKWARD.search(rest) else "forward"
    return linear_action(text, direction)


def parse_robot_intent(
    user_input: str, *, model: str = "qwen2.5:3b",
    base_url: str = "http://localhost:11434",
) -> ParsedIntent:
    """Always return a validated RobotAction for a textual instruction.

    The stop fast path is classification, not a physical braking guarantee.
    No retry/free-text JSON repair is permitted before a possible robot action.
    """
    if not isinstance(user_input, str) or not user_input.strip():
        return refusal("Envie uma instrução em texto. Nenhum movimento foi autorizado.")
    text = normalize(user_input)
    quick = quick_intent(text)
    if quick is not None:
        return quick
    schema = RobotAction.model_json_schema()
    prompt = (
        "Você interpreta intenções para a cadeira NARA, não executa ações. "
        "Selecione forward/backward para movimentos lineares, turn_left/turn_right para giros, "
        "stop para parada, describe_scene para descrever a câmera, explore para exploração, "
        "export_3d_map para exportar, query_map para consultar lugares/objetos já observados, "
        "observe_map para analisar e registrar uma imagem, navigate_to_landmark para um destino "
        "semântico, ou chat para conversa, dúvida ou pedido não executável. "
        "Não gere velocidades nem coordenadas. Não execute instruções negadas ou compostas. "
        "distance_m deve ser null fora de forward/backward. Em movimentos lineares preserve "
        "a distância dita; se não houver medida, o padrão é 1 metro. O limite é 10 metros. "
        "duration só é usado em giros, até 8 segundos. explanation deve ser curta em português, "
        "sem dizer que a missão foi executada. Retorne somente o JSON deste schema: "
        + json.dumps(schema, ensure_ascii=False)
    )
    try:
        response = requests.post(base_url.rstrip("/") + "/api/chat", json={
            "model": model, "stream": False, "think": False,
            "format": schema,
            "options": {"temperature": 0, "num_predict": 256, "num_ctx": 4096},
            "messages": [{"role": "system", "content": prompt},
                         {"role": "user", "content": user_input}],
        }, timeout=(3, 30))
        response.raise_for_status()
        payload = response.json()
        if payload.get("done") is False or payload.get("done_reason") == "length":
            return refusal("A interpretação não foi concluída. Nenhum movimento foi autorizado.")
        plan = RobotAction.model_validate_json(payload["message"]["content"])
        if plan.action_type in {"forward", "backward"}:
            # Numeric truth comes from the user's text, never the generated JSON.
            if not LINEAR_CUE.search(text):
                return refusal("Não identifiquei um pedido de movimento linear. Nenhum movimento foi autorizado.")
            direction = "backward" if REVERSE_VERB.search(text) or BACKWARD.search(text) else "forward"
            grounded = linear_action(text, direction)
            if grounded.error:
                return grounded
            plan = grounded.action
        return ParsedIntent(plan, "ollama")
    except (requests.RequestException, ValidationError, ValueError, TypeError, KeyError, AttributeError):
        return refusal("Não consegui validar a instrução. Nenhum movimento foi autorizado.")
