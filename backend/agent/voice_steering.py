"""Continuous driving detection and voice-prosody-modulated steering for NARA.

Pure, deterministic helpers with zero ROS/LLM side effects:
- Recognizes direct continuous forward commands ("ande para frente", "frente")
  as distinct from fixed-distance commands ("ande 5 metros") and door missions.
- Maps natural steering commands ("esquerda" / "direita") to a gentle 10 deg
  baseline, modulated smoothly (5-45 deg) by real microphone voice prosody
  (utterance duration, vocal intensity, pitch inflection) or typed emphasis,
  while always honoring explicit angles ("vire 90 graus", "meia volta").
- Identifies direct motion requests so safety-latched states fail closed
  deterministically without asking the LLM to improvise excuses.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import re
import unicodedata
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


DEFAULT_STEERING_ANGLE_DEG = 10.0
MIN_PROSODY_STEERING_DEG = 5.0
MAX_PROSODY_STEERING_DEG = 45.0

DEFAULT_CRUISE_SPEED_MPS = 0.25
SLOW_CRUISE_SPEED_MPS = 0.16
MIN_CRUISE_SPEED_MPS = 0.12
MAX_CRUISE_SPEED_MPS = 0.35
CRUISE_SPEED_STEP_MPS = 0.05


class VoiceProsody(BaseModel):
    """Bounded acoustic prosody features captured by the browser microphone."""

    model_config = ConfigDict(extra='forbid')

    duration_ms: float = Field(default=0.0, ge=0.0, le=15000.0, allow_inf_nan=False)
    rms_peak: float = Field(default=0.0, ge=0.0, le=1.0, allow_inf_nan=False)
    intensity_ratio: float = Field(default=1.0, ge=0.0, le=50.0, allow_inf_nan=False)
    pitch_hz: Optional[float] = Field(default=None, ge=50.0, le=600.0, allow_inf_nan=False)
    pitch_delta_hz: float = Field(default=0.0, ge=-300.0, le=300.0, allow_inf_nan=False)
    emphasis_score: Optional[float] = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)


@dataclass(frozen=True)
class SteeringResolution:
    angle_deg: float
    source: Literal['explicit', 'voice_prosody', 'text_emphasis', 'default_gentle']
    emphasis_score: float
    cue_pt: str
    cue_en: str


def _fold(text: str) -> str:
    raw = str(text or '').strip().lower()
    return ''.join(
        ch for ch in unicodedata.normalize('NFD', raw)
        if unicodedata.category(ch) != 'Mn'
    )


def _collapse_elongations(text: str) -> str:
    """Collapse repeated letters ('esqueeerda' -> 'esquerda') for pattern matching."""
    return re.sub(r'([a-z])\1{2,}', r'\1', text)


_NEGATION_RE = re.compile(
    r'\b(?:nao|nunca|jamais|pare\s+de|para\s+de|sem|dont|don\'t|do\s+not|never|stop\s+going|stop\s+turning)\b'
)
_DOOR_OR_GOAL_RE = re.compile(
    r'\b(?:porta|portas|door|doors|doorway|puxador|macaneta|handle|mesa|table|cadeira\s+da|sala|room|'
    r'quarto|cozinha|banheiro|laboratorio|lab|corredor\s+ate|objeto|object|pessoa|person|'
    r'aproxim\w*|atravess\w*|cross\w*|enter|entrar|explora\w*|mape\w*|ajuda|help)\b'
)
_EXPLICIT_ANGLE_RE = re.compile(
    r'(?<!\w)(\d+(?:[.,]\d+)?)\s*(?:°|graus?|deg(?:rees?)?)\b'
)
_HALF_TURN_RE = re.compile(
    r'\b(?:meia\s+volta|dar\s+a\s+volta|vira\w*\s+para\s+tras|turn\s+around|half\s+turn|180)\b'
)
_EXPLICIT_DISTANCE_NUM_RE = re.compile(
    r'(?<!\w)(?:\d+(?:[.,]\d+)?)\s*(?:m|cm|mm|km|metr\w*|meter\w*|centimetr\w*|centimeter\w*|mtrs?)\b'
)
_EXPLICIT_DISTANCE_WORD_RE = re.compile(
    r'\b(?:meio\s+metro|um\s+metro|dois|duas|tres|quatro|cinco|seis|sete|oito|nove|dez|'
    r'onze|doze|treze|quatorze|catorze|quinze|vinte|one|two|three|four|five|six|seven|eight|nine|ten)\s+'
    r'(?:metr\w*|meter\w*|centimetr\w*|centimeter\w*|passos?|steps?)\b'
)
_SHORT_STEP_RE = re.compile(
    r'\b(?:mais\s+perto|cheg\w*\s+perto|um\s+pouco|pouquinho|so\s+um\s+passo|um\s+passo|'
    r'a\s+little|a\s+bit|closer|slightly|one\s+step)\b'
)
_SOFTENER_RE = re.compile(
    r'\b(?:bem\s+pouco|pouquinho|um\s+pouco|de\s+leve|devagarinho|suave|levemente|'
    r'slightly|a\s+little|a\s+bit|gently|tiny\s+bit)\b'
)
_AMPLIFIER_RE = re.compile(
    r'\b(?:bastante|muito|bem\s+mais|forte|mais\s+forte|acentuad\w*|bem\s+pra|bem\s+para|'
    r'hard|harder|sharply|sharp|strongly|more|a\s+lot|much)\b'
)

_CONTINUOUS_FORWARD_PATTERNS = (
    # PT-BR natural driving phrases without explicit distance (verbs inherently implying forward motion)
    re.compile(
        r'^(?:por\s+favor\s+|pfv\s+|ei\s+|nara\s+|agora\s+|pode\s+|bora\s+|vamo\w*\s+)?'
        r'(?:and\w*|avanc\w*|segu\w*|sig\w*|continu\w*|andar|seguir|avancar)'
        r'(?:\s+(?:ae|ai|la|ali|ja|agora|reto|direto|continuamente|devagar|devagarinho|lento|mais\s+devagar|sem\s+parar))*'
        r'(?:\s+(?:para|pra|pro|em)\s+(?:a\s+)?frente)?'
        r'(?:\s+(?:ae|ai|reto|direto|continuamente|devagar|devagarinho|lento|sem\s+parar|por\s+favor))*[!.]*$'
    ),
    # PT-BR generic go verbs ('vai', 'va', 'ir', 'toca', 'partiu') REQUIRE an explicit forward/straight cue
    # so bare confirmation replies ('pode ir', 'vai') never hijack pending offers or door disambiguation.
    re.compile(
        r'^(?:por\s+favor\s+|pfv\s+|ei\s+|nara\s+|agora\s+|pode\s+|bora\s+|vamo\w*\s+)?'
        r'(?:vai|va|ir|toca|partiu)'
        r'(?:\s+(?:ae|ai|la|ali|ja|agora|devagar|devagarinho|lento))*'
        r'(?:\s+(?:(?:para|pra|pro|em)\s+(?:a\s+)?frente|reto|direto|continuamente|sem\s+parar))'
        r'(?:\s+(?:ae|ai|reto|direto|continuamente|devagar|devagarinho|lento|sem\s+parar|por\s+favor))*[!.]*$'
    ),
    re.compile(
        r'^(?:por\s+favor\s+|nara\s+)?(?:para|pra|em)\s+(?:a\s+)?frente(?:\s+(?:ae|ai|reto|direto|devagar|por\s+favor))*[!.]*$'
    ),
    re.compile(r'^(?:nara\s+)?(?:frente|reto|em\s+frente|siga|segue|continue|continua)[!.]*$'),
    # EN natural driving phrases without explicit distance (excludes bare confirmation 'go ahead')
    re.compile(
        r'^(?:please\s+|nara\s+)?(?:go|move|drive|roll|keep\s+going|head|proceed)'
        r'(?:\s+(?:straight|forward|continuously|slowly))'
        r'(?:\s+(?:straight|forward|ahead|on|continuously|slowly))*[!.]*$'
    ),
    re.compile(
        r'^(?:please\s+|nara\s+)?(?:move|drive|roll|keep\s+going|head|proceed)\s+ahead'
        r'(?:\s+(?:continuously|slowly))*[!.]*$'
    ),
    re.compile(r'^(?:please\s+|nara\s+)?(?:forward|straight\s+ahead|ahead)[!.]*$'),
)

_SLOW_START_CUE_RE = re.compile(r'\b(?:devagar|devagarinho|lento|lentamente|slowly|slow)\b')

_SPEED_SLOWER_RE = re.compile(
    r'^(?:(?:por\s+favor|pfv|nara|ei|pode|vai|va|ande|anda|siga|segue|continue|continua)\s+)*'
    r'(?:(?:bem\s+|um\s+pouco\s+)?(?:mais\s+)?devagar|devagarinho|mais\s+lento|menos\s+velocidade|'
    r'(?:diminu\w*|reduz\w*|abaix\w*)\s+(?:um\s+pouco\s+)?(?:a\s+)?velocidade|desaceler\w*|'
    r'(?:please\s+|go\s+|drive\s+|move\s+)?(?:a\s+(?:little|bit)\s+)?slower|'
    r'(?:please\s+)?slow\s+down|(?:please\s+)?(?:reduce|decrease|lower)\s+(?:the\s+)?speed)'
    r'(?:\s+(?:por\s+favor|please|agora|now|um\s+pouco|a\s+bit))*[!.]*$'
)
_SPEED_FASTER_RE = re.compile(
    r'^(?:(?:por\s+favor|pfv|nara|ei|pode|vai|va|ande|anda|siga|segue|continue|continua)\s+)*'
    r'(?:(?:um\s+pouco\s+)?mais\s+rapido|mais\s+depressa|mais\s+velocidade|'
    r'(?:aument\w*)\s+(?:um\s+pouco\s+)?(?:a\s+)?velocidade|aceler\w*|'
    r'(?:please\s+|go\s+|drive\s+|move\s+)?(?:a\s+(?:little|bit)\s+)?faster|'
    r'(?:please\s+)?speed\s+up|(?:please\s+)?increase\s+(?:the\s+)?speed)'
    r'(?:\s+(?:por\s+favor|please|agora|now|um\s+pouco|a\s+bit))*[!.]*$'
)
_SPEED_NORMAL_RE = re.compile(
    r'^(?:(?:por\s+favor|pfv|nara|ei|volte\s+para\s+a|volta\s+pra|voltar\s+para\s+a)\s+)*'
    r'(?:velocidade\s+(?:normal|padrao)|normal\s+speed|default\s+speed)'
    r'(?:\s+(?:por\s+favor|please))*[!.]*$'
)

_LEFT_WORD_RE = re.compile(r'\b(?:esquerda|esquerd\w*|left)\b')
_RIGHT_WORD_RE = re.compile(r'\b(?:direita|direit\w*|right)\b')

_CHOICE_PROMPT_CUE_RE = re.compile(
    r'\b(?:qual|quais|prefere|preferir|escolha|escolher|escolhe|informar|informe|indique|indicar|'
    r'especifique|especificar|responda|responder|diga|confirmar|confirme|opcao|opcoes|'
    r'which|prefer|choose|select|specify|confirm|answer|reply|option|options)\b'
)
_DOOR_OR_SIDE_REFERENT_RE = re.compile(
    r'\b(?:porta|portas|passagem|passagens|vao|vaos|entrada|entradas|lado|lados|direcao|direcoes|'
    r'door|doors|doorway|doorways|passage|side|direction|vidreira|vidro|abertura)\b'
)
_DISAMBIG_QUESTION_CUE_RE = re.compile(
    r'\b(?:qual|quais|prefere|preferir|escolha|escolher|informar|informe|indique|indicar|'
    r'especifique|especificar|responda|responder|diga\s+qual|preciso\s+de\s+uma\s+direcao|'
    r'nao\s+consigo\s+identificar\s+(?:com\s+certeza\s+)?(?:o\s+estado|a\s+direcao)|'
    r'which|prefer|choose|select|specify)\b'
)
_DOOR_CONTEXT_MENTION_RE = re.compile(
    r'\b(?:porta|portas|passagem|passagens|vao|vaos|entrada|entradas|door|doors|doorway|doorways|'
    r'passage|vidreira|mesa|mesas|cadeira|cadeiras|table|tables|chair|chairs)\b'
)
_PREPOSITIONAL_SIDE_REFERENT_RE = re.compile(
    r'^(?:(?:por\s+favor|pfv|nara|ei|please)\s+)?'
    r'(?:'
    r'(?:a|ao|da|do|a\s+da|o\s+da|na|pela|o\s+lado|lado)\s+(?:esquerda|esquerdo|direita|direito)'
    r'|(?:the|on\s+the|to\s+the)\s+(?:left|right)(?:\s+(?:one|side))?'
    r'|(?:left|right)\s+(?:one|side)'
    r')[!.,]*$'
)
_BARE_OR_PREP_SIDE_ONLY_RE = re.compile(
    r'^(?:(?:por\s+favor|pfv|nara|ei|please)\s+)?'
    r'(?:'
    r'(?:(?:a|ao|da|do|a\s+da|o\s+da|na|pela|o\s+lado|lado)\s+)?(?:esquerda|esquerdo|direita|direito)'
    r'|(?:(?:the|on\s+the|to\s+the)\s+)?(?:left|right)(?:\s+(?:one|side))?'
    r')[!.,]*$'
)

_STEER_LEFT_RE = re.compile(
    r'\b(?:esquerda|esquerd\w*|left)\b'
)
_STEER_RIGHT_RE = re.compile(
    r'\b(?:direita|direit\w*|right)\b'
)
_STEER_CONTEXT_OK_RE = re.compile(
    r'^(?:(?:por\s+favor|pfv|nara|ei|vai|va|vira\w*|vire|gira\w*|gire|puxa\w*|puxe|joga\w*|jogue|'
    r'curva\w*|desvia\w*|desvie|ajuste|ajusta|anda\w*|ande|para|pra|pro|a|ao|mais|um|pouco|pouquinho|'
    r'bem|muito|bastante|forte|suave|de|leve|levemente|ae|ai|agora|uns|graus|deg|degrees|'
    r'go|turn|steer|veer|nudge|bear|move|to|the|a|little|bit|slightly|more|hard|harder|sharp|sharply|gently|please|'
    r'esquerda|direita|left|right|\d+(?:[.,]\d+)?°?|\s|[!,.])+)$'
)
_DIRECT_MOTION_RE = re.compile(
    r'\b(?:and\w*|avanc\w*|recu\w*|volt\w*\s+para\s+tras|re\b|para\s+tras|pra\s+tras|'
    r'para\s+frente|pra\s+frente|em\s+frente|frente|esquerd\w*|direit\w*|'
    r'vir\w*|gir\w*|forward|backward|reverse|back\s+up|turn\s+left|turn\s+right|'
    r'go\s+left|go\s+right|go\s+forward|move\s+forward|left|right)\b'
)


def extract_explicit_angle_deg(text: str) -> Optional[float]:
    """Return explicit angle in degrees if present in user text (0 < deg <= 180)."""
    folded = _fold(text)
    if _HALF_TURN_RE.search(folded):
        return 180.0
    m = _EXPLICIT_ANGLE_RE.search(folded)
    if not m:
        return None
    try:
        val = float(m.group(1).replace(',', '.'))
    except ValueError:
        return None
    if not math.isfinite(val) or not (0.0 < val <= 180.0):
        return None
    return val


def has_explicit_distance(text: str) -> bool:
    """Return True if the text asks for a bounded distance or small single step."""
    folded = _fold(text)
    if _EXPLICIT_DISTANCE_NUM_RE.search(folded):
        return True
    if _EXPLICIT_DISTANCE_WORD_RE.search(folded):
        return True
    if _SHORT_STEP_RE.search(folded):
        return True
    # Bare number without degrees in a forward phrase (e.g. "ande 5", "avance 3")
    if re.search(r'(?<!\w)\d+(?:[.,]\d+)?(?!\w)', folded) and not _EXPLICIT_ANGLE_RE.search(folded):
        return True
    return False


def is_continuous_forward_command(text: str) -> bool:
    """True when user asks to drive forward without a distance or door/landmark goal."""
    raw = str(text or '').strip()
    if not raw or '?' in raw:
        return False
    folded = _collapse_elongations(_fold(raw))
    if not folded:
        return False
    if _NEGATION_RE.search(folded) or _DOOR_OR_GOAL_RE.search(folded):
        return False
    if _STEER_LEFT_RE.search(folded) or _STEER_RIGHT_RE.search(folded):
        return False
    if re.search(r'\b(?:tras|re|backward|reverse|back)\b', folded):
        return False
    if has_explicit_distance(folded):
        return False
    return any(pat.match(folded) for pat in _CONTINUOUS_FORWARD_PATTERNS)


def last_assistant_message(conversation_history) -> str:
    """Return the most recent assistant message if it immediately precedes the current turn."""
    if not isinstance(conversation_history, (list, tuple)) or not conversation_history:
        return ''
    for msg in reversed(conversation_history[-2:]):
        if isinstance(msg, dict) and msg.get('role') == 'assistant':
            content = str(msg.get('content') or '').strip()
            if content:
                return content
    return ''


def assistant_asked_choice_or_door_question(conversation_history) -> bool:
    """True when NARA's last message asked a door/passage/side disambiguation question."""
    msg = last_assistant_message(conversation_history)
    if not msg:
        return False
    folded = _fold(msg)
    has_qmark = '?' in msg
    has_left = bool(_LEFT_WORD_RE.search(folded))
    has_right = bool(_RIGHT_WORD_RE.search(folded))
    if has_left and has_right:
        if has_qmark or _CHOICE_PROMPT_CUE_RE.search(folded) or re.search(
            r'\b(?:esquerda|left)\s+(?:ou|or)\s+(?:a\s+)?(?:direita|right)\b'
            r'|\b(?:direita|right)\s+(?:ou|or)\s+(?:a\s+)?(?:esquerda|left)\b',
            folded,
        ):
            return True
    if _DOOR_OR_SIDE_REFERENT_RE.search(folded):
        if _DISAMBIG_QUESTION_CUE_RE.search(folded):
            return True
        if has_qmark and re.search(
            r'\b(?:esquerda|direita|left|right|qual|which|lado|side|direcao|direction|'
            r'aberta|fechada|vidro|vidreira|open|closed|glass)\b',
            folded,
        ):
            return True
    return False


def assistant_mentioned_door_context(conversation_history) -> bool:
    """True when NARA's last message asked a choice/door-offer question or listed visible doors/objects."""
    if assistant_asked_choice_or_door_question(conversation_history):
        return True
    msg = last_assistant_message(conversation_history)
    if not msg:
        return False
    folded = _fold(msg)
    if not _DOOR_CONTEXT_MENTION_RE.search(folded):
        return False
    if re.search(
        r'\b(?:nao\s+vejo\s+nenhuma|do\s+not\s+see\s+any|nao\s+consigo\s+identificar\s+nenhuma)\b',
        folded,
    ):
        return False
    if '?' in msg and re.search(
        r'\b(?:aproximar|atravessar|verificar|confirmar|confirmada|abertura|posso|deseja|'
        r'approach|cross|check|verify|confirm|confirmed|opening|can\s+i|would\s+you\s+like)\b',
        folded,
    ):
        return True
    return bool(
        re.search(r'\b(?:vejo|i\s+see|1:|2:|esquerda|direita|left|right)\b', folded)
    )


def is_prepositional_side_referent(text: str) -> bool:
    """True for prepositional/article referent answers ('a direita', 'da esquerda', 'the right')."""
    raw = str(text or '').strip()
    if not raw or '?' in raw:
        return False
    folded = _fold(raw)
    if not folded or _NEGATION_RE.search(folded):
        return False
    # Elongated exclamatory steering like 'direeeita!' is never a calm referent.
    if re.search(r'([a-z])\1{2,}', folded):
        return False
    return bool(_PREPOSITIONAL_SIDE_REFERENT_RE.match(folded))


def resolve_initial_cruise_speed(text: str) -> float:
    """Choose initial continuous cruise speed (slower when user asks for 'devagar'/'slowly')."""
    folded = _fold(text)
    if _SLOW_START_CUE_RE.search(folded):
        return SLOW_CRUISE_SPEED_MPS
    return DEFAULT_CRUISE_SPEED_MPS


def detect_speed_adjustment(text: str) -> Optional[Literal['slower', 'faster', 'normal']]:
    """Recognize bounded speed adjustment phrases during continuous cruise."""
    raw = str(text or '').strip()
    if not raw or '?' in raw:
        return None
    folded = _collapse_elongations(_fold(raw))
    if not folded or _NEGATION_RE.search(folded) or _DOOR_OR_GOAL_RE.search(folded):
        return None
    if _STEER_LEFT_RE.search(folded) or _STEER_RIGHT_RE.search(folded):
        return None
    if has_explicit_distance(folded) or extract_explicit_angle_deg(folded) is not None:
        return None
    if _SPEED_NORMAL_RE.match(folded):
        return 'normal'
    if _SPEED_SLOWER_RE.match(folded):
        return 'slower'
    if _SPEED_FASTER_RE.match(folded):
        return 'faster'
    return None


def compute_adjusted_cruise_speed(
    current_mps: float,
    adjustment: Literal['slower', 'faster', 'normal'],
) -> tuple[float, bool]:
    """Return (bounded_new_speed_mps, changed) strictly within indoor wheelchair cruise limits."""
    cur = _clamp(current_mps if math.isfinite(current_mps) else DEFAULT_CRUISE_SPEED_MPS, MIN_CRUISE_SPEED_MPS, MAX_CRUISE_SPEED_MPS)
    if adjustment == 'normal':
        target = DEFAULT_CRUISE_SPEED_MPS
    elif adjustment == 'slower':
        target = _clamp(cur - CRUISE_SPEED_STEP_MPS, MIN_CRUISE_SPEED_MPS, MAX_CRUISE_SPEED_MPS)
    else:
        target = _clamp(cur + CRUISE_SPEED_STEP_MPS, MIN_CRUISE_SPEED_MPS, MAX_CRUISE_SPEED_MPS)
    target = round(target, 2)
    return target, abs(target - round(cur, 2)) >= 0.005


_REVERSE_ARC_CUE_RE = re.compile(
    r'\b(?:de\s+re|marcha\s+re|da\s+re|dar\s+re|dando\s+re|re|recu\w*|para\s+tras|pra\s+tras|'
    r'back\s+up|backing\s+up|reverse|reversing|backward)\b'
)
_FORWARD_ARC_LINEAR_RE = re.compile(
    r'\b(?:para\s+frente|pra\s+frente|em\s+frente|avanc\w*|and\w*\s+para\s+frente|'
    r'go\s+forward|move\s+forward|forward|ahead)\b'
)
_FORWARD_ARC_TURN_RE = re.compile(
    r'\b(?:vir\w*|curv\w*|fazendo\s+curva|turning|curving|steering)\b'
)
_ARC_DISTANCE_M_RE = re.compile(r'(?<!\w)(\d+(?:[.,]\d+)?)\s*(?:m|metr\w*|meter\w*)\b')
_ARC_DISTANCE_CM_RE = re.compile(r'(?<!\w)(\d+(?:[.,]\d+)?)\s*(?:cm|centimetr\w*|centimeter\w*)\b')

DEFAULT_ARC_DISTANCE_M = 0.75
DEFAULT_ARC_ANGLE_DEG = 35.0


def detect_compound_arc_command(
    text: str,
    *,
    choice_question_active: bool = False,
) -> Optional[tuple[Literal['forward', 'backward'], Literal['left', 'right'], float, float]]:
    """Recognize 2-DOF curved maneuvers ('para a esquerda de ré', 'recua virando à esquerda',
    'dá ré pra direita', 'vai para frente virando à direita').

    Returns (linear_dir, turn_dir, distance_m, angle_deg) or None. Strictly rejects
    questions, negations, door/landmark goals, and active choice prompts.
    """
    raw = str(text or '').strip()
    if not raw or '?' in raw or choice_question_active:
        return None
    folded = _collapse_elongations(_fold(raw))
    if not folded or _NEGATION_RE.search(folded) or _DOOR_OR_GOAL_RE.search(folded):
        return None
    has_left = bool(_STEER_LEFT_RE.search(folded))
    has_right = bool(_STEER_RIGHT_RE.search(folded))
    if has_left == has_right:
        return None
    turn_dir: Literal['left', 'right'] = 'left' if has_left else 'right'

    is_reverse = bool(_REVERSE_ARC_CUE_RE.search(folded))
    is_forward_arc = (
        not is_reverse
        and bool(_FORWARD_ARC_LINEAR_RE.search(folded))
        and bool(_FORWARD_ARC_TURN_RE.search(folded))
    )
    if not is_reverse and not is_forward_arc:
        return None

    dist_m = DEFAULT_ARC_DISTANCE_M
    m_m = _ARC_DISTANCE_M_RE.search(folded)
    m_cm = _ARC_DISTANCE_CM_RE.search(folded)
    if m_m:
        try:
            dist_m = _clamp(float(m_m.group(1).replace(',', '.')), 0.30, 3.0)
        except ValueError:
            dist_m = DEFAULT_ARC_DISTANCE_M
    elif m_cm:
        try:
            dist_m = _clamp(float(m_cm.group(1).replace(',', '.')) / 100.0, 0.30, 3.0)
        except ValueError:
            dist_m = DEFAULT_ARC_DISTANCE_M
    elif re.search(r'\b(?:meio\s+metro|half\s+a?\s*meter)\b', folded):
        dist_m = 0.50

    explicit_angle = extract_explicit_angle_deg(raw)
    angle_deg = _clamp(explicit_angle, 15.0, 90.0) if explicit_angle is not None else DEFAULT_ARC_ANGLE_DEG
    return ('backward' if is_reverse else 'forward', turn_dir, round(dist_m, 2), round(angle_deg, 1))


def detect_direct_steering_command(
    text: str,
    *,
    choice_question_active: bool = False,
    door_or_choice_context: bool = False,
    in_continuous_cruise: bool = False,
) -> Optional[Literal['turn_left', 'turn_right']]:
    """Recognize direct left/right steering commands ('esquerda', 'esqueeerda', 'direita').

    Context-aware:
    - During active continuous cruise, steering commands stay instant and responsive.
    - When a pending dialogue or assistant door/side choice question is active (and not
      in continuous cruise), never hijack short side replies ('a direita', 'direita', etc.).
    - When a door/choice context was just displayed, distinguish prepositional referent
      answers ('a direita', 'à direita', 'da direita', 'a esquerda', 'da esquerda') from
      bare/verb steering ('esquerda', 'direita', 'vai pra direita', 'esqueeerda!').
    """
    raw = str(text or '').strip()
    if not raw or '?' in raw:
        return None
    folded = _collapse_elongations(_fold(raw))
    if not folded:
        return None
    if _NEGATION_RE.search(folded) or _DOOR_OR_GOAL_RE.search(folded):
        return None
    if not in_continuous_cruise:
        if choice_question_active:
            return None
        if door_or_choice_context and is_prepositional_side_referent(raw):
            return None
    # Linear sideways move with explicit meters (e.g. "ande 2 metros para a esquerda") is move_left, not turn_left.
    if _EXPLICIT_DISTANCE_NUM_RE.search(folded) or _EXPLICIT_DISTANCE_WORD_RE.search(folded):
        return None
    has_left = bool(_STEER_LEFT_RE.search(folded))
    has_right = bool(_STEER_RIGHT_RE.search(folded))
    if has_left == has_right:
        return None
    if not _STEER_CONTEXT_OK_RE.match(folded):
        return None
    return 'turn_left' if has_left else 'turn_right'


def is_direct_motion_request(
    text: str,
    *,
    choice_question_active: bool = False,
    door_or_choice_context: bool = False,
) -> bool:
    """True for clear direct motion commands that must fail closed cleanly under estop."""
    raw = str(text or '').strip()
    if not raw or '?' in raw:
        return False
    folded = _collapse_elongations(_fold(raw))
    if not folded or _NEGATION_RE.search(folded):
        return False
    if choice_question_active and _BARE_OR_PREP_SIDE_ONLY_RE.match(_fold(raw)):
        return False
    if door_or_choice_context and is_prepositional_side_referent(raw):
        return False
    if is_continuous_forward_command(raw) or detect_compound_arc_command(
        raw, choice_question_active=choice_question_active,
    ) is not None or detect_direct_steering_command(
        raw,
        choice_question_active=choice_question_active,
        door_or_choice_context=door_or_choice_context,
    ) is not None:
        return True
    if _DOOR_OR_GOAL_RE.search(folded):
        return False
    return bool(_DIRECT_MOTION_RE.search(folded))


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(val)))


def _compute_voice_emphasis(prosody: VoiceProsody) -> float:
    if prosody.emphasis_score is not None and math.isfinite(prosody.emphasis_score):
        return _clamp(prosody.emphasis_score, 0.0, 1.0)
    # 380 ms crisp word -> 0.0; ~930 ms stretched -> 0.5; >=1480 ms held -> 1.0
    dur_norm = _clamp((prosody.duration_ms - 380.0) / 1100.0, 0.0, 1.0)
    # Normal voice intensity_ratio ~1.8 -> 0.0; loud emphatic ~6.3 -> 1.0
    int_norm = _clamp((prosody.intensity_ratio - 1.8) / 4.5, 0.0, 1.0)
    # Pitch inflection delta (Hz excursion during utterance)
    pitch_norm = _clamp(abs(prosody.pitch_delta_hz) / 85.0, 0.0, 1.0)
    return _clamp(0.50 * dur_norm + 0.30 * int_norm + 0.20 * pitch_norm, 0.0, 1.0)


def _compute_text_emphasis(text: str) -> tuple[Optional[float], bool]:
    """Return (emphasis_in_0_1_or_None, is_softener) from typed prosody/modifiers."""
    raw = str(text or '').strip()
    folded = _fold(raw)
    if _SOFTENER_RE.search(folded):
        return 0.0, True
    # Count longest stretched letter run beyond normal spelling (e.g. 'esqueeerda' -> extra=2)
    extra_chars = 0
    for m in re.finditer(r'([a-z])\1{2,}', folded):
        extra_chars = max(extra_chars, len(m.group(0)) - 1)
    exclamations = raw.count('!')
    letters = [c for c in raw if c.isalpha()]
    all_caps = len(letters) >= 4 and all(c.isupper() for c in letters)
    has_amp = bool(_AMPLIFIER_RE.search(folded))
    if extra_chars == 0 and exclamations == 0 and not all_caps and not has_amp:
        return None, False
    score = 0.0
    if extra_chars > 0:
        score = max(score, _clamp(0.22 + 0.14 * extra_chars, 0.0, 0.90))
    if has_amp:
        score = max(score, 0.58)
    if all_caps:
        score = max(score, 0.45)
    if exclamations > 0:
        score = _clamp(score + min(0.30, 0.15 * exclamations), 0.0, 1.0)
    return score, False


def resolve_steering_angle(
    user_text: str,
    *,
    base_angle_deg: float = DEFAULT_STEERING_ANGLE_DEG,
    prosody: Optional[VoiceProsody | dict] = None,
    explicit_angle_deg: Optional[float] = None,
) -> SteeringResolution:
    """Compute bounded steering angle from explicit degrees, voice prosody, or gentle 10 deg default."""
    text_explicit = extract_explicit_angle_deg(user_text)
    if text_explicit is not None:
        return SteeringResolution(
            angle_deg=round(text_explicit, 1),
            source='explicit',
            emphasis_score=0.0,
            cue_pt=f'ângulo explícito de {text_explicit:g}°',
            cue_en=f'explicit angle {text_explicit:g}°',
        )
    if explicit_angle_deg is not None and math.isfinite(explicit_angle_deg) and 0.0 < explicit_angle_deg <= 180.0:
        return SteeringResolution(
            angle_deg=round(float(explicit_angle_deg), 1),
            source='explicit',
            emphasis_score=0.0,
            cue_pt=f'ângulo explícito de {explicit_angle_deg:g}°',
            cue_en=f'explicit angle {explicit_angle_deg:g}°',
        )

    parsed_prosody: Optional[VoiceProsody] = None
    if isinstance(prosody, VoiceProsody):
        parsed_prosody = prosody
    elif isinstance(prosody, dict):
        try:
            parsed_prosody = VoiceProsody.model_validate(prosody)
        except Exception:
            parsed_prosody = None

    text_emph, is_soft = _compute_text_emphasis(user_text)
    if is_soft and parsed_prosody is None:
        angle = round(max(MIN_PROSODY_STEERING_DEG, base_angle_deg * 0.6), 1)
        return SteeringResolution(
            angle_deg=angle,
            source='text_emphasis',
            emphasis_score=0.0,
            cue_pt='ajuste leve',
            cue_en='gentle nudge',
        )

    if parsed_prosody is not None and (parsed_prosody.duration_ms > 0.0 or parsed_prosody.emphasis_score is not None):
        v_emph = _compute_voice_emphasis(parsed_prosody)
        if is_soft:
            v_emph *= 0.45
        elif text_emph is not None:
            v_emph = max(v_emph, text_emph)
        # Gentle voice (v_emph ~0.06) -> ~10 deg; moderate (~0.45) -> ~24 deg; strong (1.0) -> 45 deg
        angle = _clamp(
            8.0 + (MAX_PROSODY_STEERING_DEG - 8.0) * (v_emph ** 1.05),
            MIN_PROSODY_STEERING_DEG,
            MAX_PROSODY_STEERING_DEG,
        )
        angle = round(angle, 1)
        dur_ms = int(round(parsed_prosody.duration_ms))
        if v_emph < 0.25:
            cue_pt = f'entonação suave ({dur_ms} ms)' if dur_ms > 0 else 'entonação suave'
            cue_en = f'soft intonation ({dur_ms} ms)' if dur_ms > 0 else 'soft intonation'
        elif v_emph < 0.60:
            cue_pt = f'entonação moderada ({dur_ms} ms)' if dur_ms > 0 else 'entonação moderada'
            cue_en = f'moderate intonation ({dur_ms} ms)' if dur_ms > 0 else 'moderate intonation'
        else:
            cue_pt = f'entonação prolongada/forte ({dur_ms} ms)' if dur_ms > 0 else 'entonação forte'
            cue_en = f'sustained/strong intonation ({dur_ms} ms)' if dur_ms > 0 else 'strong intonation'
        return SteeringResolution(
            angle_deg=angle,
            source='voice_prosody',
            emphasis_score=round(v_emph, 3),
            cue_pt=cue_pt,
            cue_en=cue_en,
        )

    if text_emph is not None:
        angle = round(
            _clamp(
                base_angle_deg + (MAX_PROSODY_STEERING_DEG - base_angle_deg) * (text_emph ** 1.05),
                MIN_PROSODY_STEERING_DEG,
                MAX_PROSODY_STEERING_DEG,
            ),
            1,
        )
        return SteeringResolution(
            angle_deg=angle,
            source='text_emphasis',
            emphasis_score=round(text_emph, 3),
            cue_pt='ênfase prolongada',
            cue_en='prolonged emphasis',
        )

    return SteeringResolution(
        angle_deg=round(float(base_angle_deg), 1),
        source='default_gentle',
        emphasis_score=0.0,
        cue_pt='ajuste padrão suave',
        cue_en='gentle default nudge',
    )
