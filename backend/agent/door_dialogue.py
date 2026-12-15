"""Resolve spatial language against observations, with bounded clarification state.

The language model supplies a relation, never an actuator coordinate. This module
filters sensor candidates and refuses to silently choose among multiple matches.
"""
import copy
from difflib import SequenceMatcher
import math
import re
import threading
import time
import unicodedata
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from backend.agent.locale import tr
from core.nara_pilot_contract import MIN_NAVIGABLE_DOOR_WIDTH_M, TIE_BREAK_M


def normalized(value):
    return ''.join(
        c for c in unicodedata.normalize('NFD', (value or '').casefold())
        if unicodedata.category(c) != 'Mn'
    )


_TYPO_SUBSTITUTIONS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r'\b(?:fertente|fernte|frent|frnte|frentte)\b'), 'frente'),
    (re.compile(r'\b(para|pra|de|em|na|a|da|pela)\s+frete\b'), r'\1 frente'),
    (re.compile(r'\b(?:frnot|fornt)\b'), 'front'),
    (re.compile(r'\binfront\b'), 'in front'),
    (re.compile(r'\b(?:esuqerda|esqurda|esquerd|ezquerda|esqueda|eskerda|iskerda|esqrda|esq|esqureda|esqerda)\b'), 'esquerda'),
    (re.compile(r'\b(?:lfet|lefft)\b'), 'left'),
    (re.compile(r'\b(?:direta|dirita|dreita|diretia|direit|diireita|direitta|direira|dirieta|dirieita|dierita)\b'), 'direita'),
    (re.compile(r'\b(?:rigth|rihgt)\b'), 'right'),
    (re.compile(r'\bada\s+(?=(?:esquerda|direita|frente)\b)'), 'a da '),
    (re.compile(r'\b(?:fexad|feixad)([ao]s?)\b'), r'fechad\1'),
    (re.compile(r'\bfechad\b'), 'fechada'),
    (re.compile(r'\b(?:prota|prta|pota|potra|portta|poorta|portaa|pprta)\b'), 'porta'),
    (re.compile(r'\b(porta)\s+fecha\b'), r'\1 fechada'),
    (re.compile(r'\b(?:clsoed|closd)\b'), 'closed'),
    (re.compile(r'\b(?:abert|abrta)\b'), 'aberta'),
    (re.compile(r'\bporta\s+divido\b'), 'porta de vidro'),
    (re.compile(r'\b(?:vidru|vidr|vrido|virdo)\b'), 'vidro'),
    (re.compile(r'\b(?:galss|glas)\b'), 'glass'),
    (re.compile(r'\b(left|right|open|closed|glass|the|that|this|other)\s+dor\b'), r'\1 door'),
    (re.compile(r'\b(?:atravess|atravece|atravexe|atraveca|atravese)\b'), 'atravesse'),
    (re.compile(r'\b(?:pase|pasa|pasar)\b'), 'passe'),
    (re.compile(r'\bcorss\b'), 'cross'),
    (re.compile(r'\bthrouhg\b'), 'through'),
    (re.compile(r'\b(?:aprocim|aprossim)(\w*)\b'), r'aproxim\1'),
    (re.compile(r'\b(?:apraoch|aproach)\b'), 'approach'),
    (re.compile(r'\b(?:forword|foward)\b'), 'forward'),
    (re.compile(r'\bstright\b'), 'straight'),
)


def canonicalize_domain_typos(text: str) -> str:
    """Normalize common PT-BR/EN keyboard & ASR typos on accent-folded text.

    Used strictly inside Python grounding/safety helpers; raw user text sent in
    ChatML messages[-1]['content'] is never mutated.
    """
    out = ' '.join(normalized(text).split())
    for pattern, repl in _TYPO_SUBSTITUTIONS:
        out = pattern.sub(repl, out)
    return out


_DOOR_TYPO_LLM_SANITIZER: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r'\b(?:p[óòôõ]rta|port[áàâã]|prta|prota|pprta|portta|poorta|portaa|prtoa)\b', re.IGNORECASE), 'porta'),
    (re.compile(r'\b(?:p[óòôõ]rtas|port[áàâã]s|prtas|protas|pprtas|porttas|poortas|portaas|prtoas)\b', re.IGNORECASE), 'portas'),
)


def _preserve_word_case(source: str, replacement: str) -> str:
    if source.isupper():
        return replacement.upper()
    if source[:1].isupper():
        return replacement[:1].upper() + replacement[1:]
    return replacement


def sanitize_llm_user_input(text: str) -> str:
    """Sanitize bogus consonant diacritics (e.g. ABNT2 dead-key 'ṕorta' -> 'porta') and
    unambiguous door-word typos ('prta'/'prota'/'pórta' -> 'porta') before LLM tokenization,
    while preserving all valid PT-BR/EN vowel accents, 'ç', 'ñ', punctuation, and prosody."""
    if not isinstance(text, str) or not text:
        return '' if text is None else str(text)
    decomposed = unicodedata.normalize('NFD', text)
    cleaned_chars: list[str] = []
    last_base = ''
    for ch in decomposed:
        if unicodedata.category(ch) == 'Mn':
            base_low = last_base.casefold()
            keep = (
                base_low in {'a', 'e', 'i', 'o', 'u'}
                or (base_low == 'c' and ch == '\u0327')
                or (base_low == 'n' and ch == '\u0303')
            )
            if keep:
                cleaned_chars.append(ch)
        else:
            cleaned_chars.append(ch)
            last_base = ch
    out = unicodedata.normalize('NFC', ''.join(cleaned_chars))
    for pattern, repl in _DOOR_TYPO_LLM_SANITIZER:
        out = pattern.sub(lambda m, r=repl: _preserve_word_case(m.group(0), r), out)
    return out


class DoorReference(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    side: Literal['unspecified', 'left', 'right', 'front'] = Field(
        default='unspecified',
        description='Lado indicado na mensagem atual: direita = right; esquerda = left; frente = front. unspecified apenas quando nenhum lado foi informado.',
    )
    proximity: Literal['unspecified', 'nearest', 'farthest'] = 'unspecified'
    option: int | None = Field(
        default=None,
        ge=1,
        le=6,
        description='Número ou ordinal da lista exibida que a pessoa disse AGORA (primeira=1, segunda=2). null quando não escolheu por número. Não converter um lado em número nem um número em lado.',
    )
    anaphora: Literal['none', 'this', 'other'] = Field(
        default='none',
        description="Referência anafórica na mensagem atual: 'this' para essa/esta/aquela/mesma/dela/it; 'other' para a outra/diferente/other; 'none' caso contrário.",
    )
    door_state: Literal['unspecified', 'closed', 'open', 'glass', 'uncertain', 'narrow'] = Field(
        default='unspecified',
        description="Estado/material da porta dito na mensagem atual: 'closed' (fechada/closed), 'glass' (de vidro/glass), 'open' (aberta/open), 'uncertain' (incerta/uncertain), 'narrow' (estreita/narrow), 'unspecified' caso contrário.",
    )
    reference_text: str = Field(
        default='',
        max_length=160,
        description='Exact words in the current user message identifying the door. Empty for unspecified door.',
    )


_APPROACH_CLOSER_RE = re.compile(
    r'\b(?:cheg\w*|aproxim\w*|venh\w*|vem|fic\w*|and\w*|avanc\w*)\s+(?:um\s+pouco\s+)?(?:mais\s+)?perto\b'
    r'|\b(?:come|get|move|go|drive|pull|step)\s+(?:a\s+(?:little|bit)\s+)?closer\b'
)

# Strips frontal standoff POSTURE prepositions ("de frente à porta", "para a frente da porta",
# "in front of the left door", "in front of it") before testing side == 'front', while
# preserving genuine egocentric front selectors ("à minha frente", "porta à frente", "in front of me").
_POSTURE_FRONT_RE = re.compile(
    r'\b(?:'
    r'(?:de|em)\s+frente\s+(?:para|pra|[aao]|da|do|de|com|na|nessa|nesta|naquela|dela)\b'
    r'|(?:na|para\s+a|pra\s+a|pra|pela)\s+frente\s+(?:da|do|de|dessa|desta|daquela|dela)\b'
    r'|(?:right\s+|just\s+|safely\s+)?in\s+front\s+of\s+(?!me\b|us\b|the\s+wheelchair\b|the\s+chair\b)'
    r')'
)

_ANAPHORA_RE = {
    'this': re.compile(
        r'\b(?:'
        r'ess[ae]s?|est[ae]s?|aquel[ae]s?|mesm[ao]s?|nel[ae]|ness[ae]|nest[ae]|naquel[ae]|del[ae]|'
        r'(?:para|pra|ate|por|com|a|de)\s+el[ae]s?|'
        r'this(?:\s+one|\s+door|\s+doorway|\s+table|\s+chair)?|'
        r'that(?:\s+one|\s+door|\s+doorway|\s+table|\s+chair)?|'
        r'same(?:\s+one|\s+door)?|'
        r'(?:in\s+front\s+of|through|near|at|by|to|into|facing|face|open|reach|check|inspect|toward|towards)\s+it|'
        r'(?:cross|enter|approach)\s+it'
        r')\b'
    ),
    'other': re.compile(
        r'\b(?:'
        r'outr[ao]s?|diferente|contrari[ao]|restante|'
        r'other(?:\s+one|\s+door|\s+doorway|\s+table|\s+chair)?|'
        r'another(?:\s+one|\s+door|\s+doorway)?|'
        r'opposite\s+(?:one|door)'
        r')\b'
    ),
}

_DOOR_STATE_RE = {
    'glass': re.compile(r'\b(?:vidr\w*|envidracad\w*|blindex|glass|transparent)\b'),
    'closed': re.compile(r'\b(?:fechad\w*|trancad\w*|bloquead\w*|closed|shut|locked|blocked)\b'),
    'open': re.compile(
        r'\b(?:abert\w*|destrancad\w*|vao\s+livre|passagem\s+livre|unlocked|clear\s+doorway)\b'
        r'|\b(?:the|an|this|that|which)\s+open\s+(?:door|doorway|one|passage|entrance)\b'
        r'|\b(?:door|doorway|one)\s+(?:that\s+is\s+|which\s+is\s+|is\s+)open\b'
        r'|\bopen\s+(?:left|right|front)\s+(?:door|doorway)\b'
        r'|^\s*(?:the\s+)?open\s+one\b'
    ),
    'uncertain': re.compile(r'\b(?:incert\w*|nao\s+confirmad\w*|uncertain|unconfirmed|unverified)\b'),
    'narrow': re.compile(
        r'\b(?:estreit\w*|apertad[ao]s?|narrow\w*|'
        r'tight(?:\s+(?:door|doorway|opening|gap|passage))?|slim|cramped|'
        r'(?:porta|vao|abertura|passagem)\s+pequen[ao]s?|'
        r'(?:0[.,][5678]\d?\s*m|[5678]\d\s*cm)\s+(?:de\s+(?:largura|vao)|wide))\b'
    ),
}

_OPTION_PATTERNS = {
    1: re.compile(
        r'\b1(?:[aoºª°]|st)?\b|\bprimeir\w*\b|\bfirst\b|\b(?:um|uma)\b'
        r'|\b(?:option|number)\s+one\b|^\s*one\s*[.!?,]*$'
    ),
    2: re.compile(r'\b2(?:[aoºª°]|nd)?\b|\bsegund\w*\b|\bsecond\b|\b(?:dois|duas|two)\b'),
    3: re.compile(r'\b3(?:[aoºª°]|rd)?\b|\bterceir\w*\b|\bthird\b|\b(?:tres|three)\b'),
    4: re.compile(r'\b4(?:[aoºª°]|th)?\b|\bquart\w*\b|\bfourth\b|\b(?:quatro|four)\b'),
    5: re.compile(r'\b5(?:[aoºª°]|th)?\b|\bquint\w*\b|\bfifth\b|\b(?:cinco|five)\b'),
    6: re.compile(r'\b6(?:[aoºª°]|th)?\b|\bsext\w*\b|\bsixth\b|\b(?:seis|six)\b'),
}


_STRICT_OPTION_1_RE = re.compile(
    r'\b1(?:[aoºª°]|st)?\b|\bprimeir\w*\b|\bfirst\b'
    r'|\b(?:opcao|numero|option|number)\s+(?:um|uma|one)\b'
    r'|^\s*(?:a\s+)?(?:um|uma|one)\s*[.!?,]*$'
)


def extract_door_reference(text: str, *, has_displayed_list: bool = False) -> DoorReference:
    """Deterministically extract a grounded DoorReference directly from a user utterance.

    Conservative and fail-closed: conflicting sides/options remain 'unspecified'/None,
    posture clauses ('de frente à porta') never become side='front', and indefinite
    articles ('uma porta') never become option=1.
    """
    raw = str(text or '').strip()
    evidence = canonicalize_domain_typos(normalized(raw))
    side_evidence = _POSTURE_FRONT_RE.sub(' ', evidence)

    has_left = bool(re.search(r'\b(?:esquerd\w*|left(?:\s*-?\s*hand)?)\b', side_evidence))
    has_right = bool(re.search(r'\b(?:direit\w*|right(?:\s*-?\s*hand)?)\b', side_evidence))
    has_front = bool(
        re.search(
            r'\b(?:frente|frontal|central|centro|meio|front|ahead|straight\s+ahead|center|centre|middle)\b',
            side_evidence,
        )
    )
    matched_sides = [
        name for name, hit in (('left', has_left), ('right', has_right), ('front', has_front)) if hit
    ]
    side: Literal['unspecified', 'left', 'right', 'front'] = (
        matched_sides[0] if len(matched_sides) == 1 else 'unspecified'
    )

    has_nearest = (
        not _APPROACH_CLOSER_RE.search(evidence)
        and bool(
            re.search(
                r'\b(?:mais\s+proxim\w*|proxim[ao]s?|'
                r'(?:[ao]s?|porta|mesa|cadeira|objeto|entrada|opcao)\s+mais\s+perto|'
                r'nearest|closest|(?:the|door|table|chair|one)\s+closer\s+to\s+(?:me|us))\b',
                evidence,
            )
        )
    )
    has_farthest = bool(re.search(r'\b(?:longe|distante|afastad\w*|farthest|furthest|farther|further)\b', evidence))
    proximity: Literal['unspecified', 'nearest', 'farthest'] = (
        'nearest' if has_nearest and not has_farthest
        else 'farthest' if has_farthest and not has_nearest
        else 'unspecified'
    )

    option: int | None = None
    if has_displayed_list:
        opt_evidence = re.sub(
            r'(?<!\w)\d+(?:[.,]\d+)?\s*(?:m|cm|mm|km|metr\w*|meter\w*|centimetr\w*|centimeter\w*|mtrs?|graus?|deg(?:rees?)?)\b',
            ' ',
            evidence,
        )
        matched_opts: list[int] = []
        for opt_num, pat in _OPTION_PATTERNS.items():
            eff_pat = _STRICT_OPTION_1_RE if opt_num == 1 else pat
            if eff_pat.search(opt_evidence):
                matched_opts.append(opt_num)
        if len(matched_opts) == 1:
            option = matched_opts[0]

    anaphora: Literal['none', 'this', 'other'] = 'none'
    if _ANAPHORA_RE['other'].search(evidence):
        anaphora = 'other'
    elif _ANAPHORA_RE['this'].search(evidence) and side == 'unspecified' and option is None:
        anaphora = 'this'

    door_state: Literal['unspecified', 'closed', 'open', 'glass', 'uncertain', 'narrow'] = 'unspecified'
    if _DOOR_STATE_RE['glass'].search(evidence) and not re.search(r'\b(?:sem|without|no)\s+(?:vidro|glass)\b', evidence):
        door_state = 'glass'
    elif _DOOR_STATE_RE['closed'].search(evidence) and not re.search(
        r'\b(?:nao|not|isnt)\s+(?:esta\s+)?(?:fechad\w*|closed)\b', evidence
    ):
        door_state = 'closed'
    elif _DOOR_STATE_RE['open'].search(evidence) and not re.search(
        r'\b(?:nao|not|isnt)\s+(?:esta\s+)?(?:abert\w*|open)\b', evidence
    ):
        door_state = 'open'
    elif _DOOR_STATE_RE['uncertain'].search(evidence):
        door_state = 'uncertain'
    elif _DOOR_STATE_RE['narrow'].search(evidence) and not re.search(
        r'\b(?:nao|not|isnt)\s+(?:esta\s+|e\s+|is\s+)?(?:estreit\w*|apertad[ao]s?|narrow\w*)\b', evidence
    ):
        door_state = 'narrow'

    return DoorReference(
        side=side,
        proximity=proximity,
        option=option,
        anaphora=anaphora,
        door_state=door_state,
        reference_text=raw[:160],
    )


def side_label_pt(side):
    """Natural Portuguese spatial side label for doorway references."""
    return {'left': 'à esquerda', 'right': 'à direita', 'front': 'à frente'}.get(side, 'à frente')


def side_label(side, lang: str = 'pt-BR') -> str:
    if lang == 'en-US':
        return {'left': 'on the left', 'right': 'on the right', 'front': 'ahead'}.get(side, 'ahead')
    return side_label_pt(side)


def _option_is_closed(portal: dict) -> bool:
    return (
        portal.get('state') in {'closed_hypothesis', 'glass_hypothesis', 'unknown_hypothesis'}
        or bool(portal.get('blocking_surface_measured'))
    )


def _option_is_glass(portal: dict) -> bool:
    return bool(
        portal.get('glass')
        or portal.get('glass_barrier_detected')
        or portal.get('glass_hypothesis')
        or portal.get('glass_detected')
        or portal.get('kind') == 'glass_sliding'
    )


def _option_is_narrow(portal: dict) -> bool:
    st = str(portal.get('state') or '').strip().lower()
    if st in {'narrow', 'too_narrow', 'portal_too_narrow'}:
        return True
    for key in ('width_m', 'clear_width_m'):
        w = portal.get(key)
        if (
            isinstance(w, (int, float))
            and not isinstance(w, bool)
            and math.isfinite(w)
            and 0.0 < float(w) < MIN_NAVIGABLE_DOOR_WIDTH_M
        ):
            return True
    return False


def door_options(portals):
    result = []
    for portal in sorted(portals, key=lambda p: -p.get('bearing_deg', 0))[:6]:
        bearing = portal.get('bearing_deg', 0)
        side = 'left' if bearing > 12 else 'right' if bearing < -12 else 'front'
        state = portal.get('state', 'opening_uncertain')
        blocking = bool(portal.get('blocking_surface_measured'))
        glass = _option_is_glass(portal)
        if blocking and state == 'opening_uncertain':
            state = 'closed_hypothesis'
        option = {
            'id': portal['id'],
            'option': len(result) + 1,
            'side': side,
            'distance_m': portal.get('distance_m'),
            'bearing_deg': bearing,
            'state': state,
        }
        if blocking:
            option['blocking_surface_measured'] = True
        if glass:
            option['glass'] = True
        if portal.get('kind'):
            option['kind'] = portal['kind']
        if 'needs_frontal_inspection' in portal:
            option['needs_frontal_inspection'] = bool(portal['needs_frontal_inspection'])
        for wkey in ('width_m', 'clear_width_m'):
            wval = portal.get(wkey)
            if isinstance(wval, (int, float)) and not isinstance(wval, bool) and math.isfinite(wval):
                option[wkey] = float(wval)
        result.append(option)
    return result


def _status_suffix(p: dict, lang: str = 'pt-BR') -> str:
    closed = _option_is_closed(p)
    glass = _option_is_glass(p)
    state = p.get('state')
    if lang == 'en-US':
        if closed and glass:
            return ' (appears closed, glass)'
        if closed:
            return ' (appears closed)'
        if state in {'open_measured', 'open_confirmed', 'open'}:
            return ' (confirmed open)'
        if state == 'opening_uncertain':
            return ' (opening still uncertain)'
        return ''
    if closed and glass:
        return ' (parece fechada, vidro)'
    if closed:
        return ' (parece fechada)'
    if state in {'open_measured', 'open_confirmed', 'open'}:
        return ' (abertura confirmada)'
    if state == 'opening_uncertain':
        return ' (abertura ainda incerta)'
    return ''


def _format_door_choices(options, *, lang: str = 'pt-BR') -> list[str]:
    choices = []
    for p in options:
        distance = p.get('distance_m')
        if isinstance(distance, (int, float)) and not isinstance(distance, bool) and math.isfinite(distance):
            suffix = f', at {distance:.1f} m' if lang == 'en-US' else f', a {distance:.1f} m'
        else:
            suffix = ''
        status = _status_suffix(p, lang=lang)
        choices.append(f"{p['option']}: {side_label(p['side'], lang=lang)}{suffix}{status}")
    return choices


def question(options, prefix='', *, goal: str = 'cross_door', lang: str = 'pt-BR'):
    if not options:
        if lang == 'en-US':
            verb_en = 'approach' if goal == 'approach_door' else 'cross'
            return (
                prefix
                + f'I do not see any recently localized doorway to {verb_en} right now. '
                'I can check again with the camera; no motion was sent.'
            )
        verb_pt = 'se aproximar' if goal == 'approach_door' else 'atravessar'
        return (
            prefix
            + f'Ainda não vejo nenhuma porta localizada recentemente para {verb_pt}. '
            'Posso observar novamente com a câmera; nenhum movimento foi enviado.'
        )
    choices = _format_door_choices(options, lang=lang)
    if len(options) == 1:
        if lang == 'en-US':
            verb_en = 'approach' if goal == 'approach_door' else 'cross'
            return prefix + f'I only see 1 door ({choices[0]}). Would you like to {verb_en} that door?'
        action_pt = 'se aproximar dessa porta' if goal == 'approach_door' else 'atravessar essa porta'
        return prefix + f'Vejo apenas 1 porta ({choices[0]}). Deseja {action_pt}?'
    if lang == 'en-US':
        verb_en = 'approach' if goal == 'approach_door' else 'cross'
        return (
            prefix
            + f'Which door would you like to {verb_en}? I see {len(options)}: '
            + '; '.join(choices)
            + '. You can answer by side, state, or option number.'
        )
    verb_pt = 'se aproximar' if goal == 'approach_door' else 'atravessar'
    return (
        prefix
        + f'Qual porta você quer {verb_pt}? Vejo {len(options)}: '
        + '; '.join(choices)
        + '. Pode responder pelo lado ou pelo número.'
    )


def visible_door_report(portals, *, lang: str = 'pt-BR'):
    """Count current structured observations, never an inferred VLM inventory."""
    options = door_options(portals)
    if not options:
        return tr(
            lang,
            'Não vejo nenhuma porta localizada com observações recentes. Isso não prova que não existam portas; posso observar novamente com a câmera.',
            'I do not see any localized doorway in recent observations. That does not prove there are no doors; I can check again with the camera.',
        )
    listing = '; '.join(_format_door_choices(options, lang=lang))
    if lang == 'en-US':
        noun = 'door' if len(options) == 1 else 'doors'
        return (
            f'I see {len(options)} {noun}: {listing}. '
            'If you want to cross a doorway whose opening is not yet confirmed, '
            'I can move to a frontal spot to check with my camera and LiDAR before crossing.'
        )
    noun = 'porta' if len(options) == 1 else 'portas'
    return (
        f'Vejo {len(options)} {noun}: {listing}. '
        'Se quiser atravessar uma porta cuja abertura ainda não foi confirmada, '
        'posso me aproximar de frente para verificar com a câmera e o LiDAR antes de passar.'
    )


def _ground_reference(ref, text):
    """Check the model's spatial/state evidence against the current utterance."""
    raw_norm = normalized(text)
    evidence = canonicalize_domain_typos(raw_norm)
    side_evidence = _POSTURE_FRONT_RE.sub(' ', evidence)

    relations = {
        'left': r'\b(?:esquerd\w*|left(?:\s*-?\s*hand)?)\b',
        'right': r'\b(?:direit\w*|right(?:\s*-?\s*hand)?)\b',
        'front': r'\b(?:frente|frontal|central|centro|meio|front|ahead|straight\s+ahead|center|centre|middle)\b',
        'nearest': (
            r'\b(?:mais\s+proxim\w*|proxim[ao]s?|'
            r'(?:[ao]s?|porta|mesa|cadeira|objeto|entrada|opcao)\s+mais\s+perto|'
            r'nearest|closest|(?:the|door|table|chair|one)\s+closer\s+to\s+(?:me|us))\b'
        ),
        'farthest': r'\b(?:longe|distante|afastad\w*|farthest|furthest|farther|further)\b',
    }
    fields = {
        'side': 'unspecified',
        'proximity': 'unspecified',
        'option': None,
        'anaphora': 'none',
        'door_state': 'unspecified',
    }

    for field in ('side', 'proximity'):
        value = getattr(ref, field, 'unspecified')
        target_text = side_evidence if field == 'side' else evidence
        if value != 'unspecified':
            if field == 'proximity' and value == 'nearest' and _APPROACH_CLOSER_RE.search(evidence):
                continue
            if re.search(relations[value], target_text):
                fields[field] = value
                continue
        if field == 'side' and value in {'left', 'right', 'front'}:
            canon_targets = {
                'left': ('esquerda', 'left'),
                'right': ('direita', 'right'),
                'front': ('frente', 'front'),
            }[value]
            tokens = re.findall(r'\w+', side_evidence)
            if any(
                len(token) >= 5 and token[0] == target[0] and SequenceMatcher(None, target, token).ratio() >= .78
                for token in tokens
                for target in canon_targets
            ):
                fields[field] = value

    if ref.option is not None and ref.option in _OPTION_PATTERNS:
        if _OPTION_PATTERNS[ref.option].search(evidence):
            fields['option'] = ref.option

    ref_anaphora = getattr(ref, 'anaphora', 'none')
    if ref_anaphora != 'none' and _ANAPHORA_RE[ref_anaphora].search(evidence):
        fields['anaphora'] = ref_anaphora

    ref_state = getattr(ref, 'door_state', 'unspecified')
    if ref_state != 'unspecified' and _DOOR_STATE_RE[ref_state].search(evidence):
        fields['door_state'] = ref_state

    # Lexical recovery for explicit door_state when model omitted it or mis-set side='front' on posture.
    if fields['door_state'] == 'unspecified':
        if _DOOR_STATE_RE['glass'].search(evidence) and not re.search(r'\b(?:sem|without|no)\s+(?:vidro|glass)\b', evidence):
            fields['door_state'] = 'glass'
        elif _DOOR_STATE_RE['closed'].search(evidence) and not re.search(
            r'\b(?:nao|not|isnt)\s+(?:esta\s+)?(?:fechad\w*|closed)\b', evidence
        ):
            fields['door_state'] = 'closed'
        elif _DOOR_STATE_RE['open'].search(evidence) and not re.search(
            r'\b(?:nao|not|isnt)\s+(?:esta\s+)?(?:abert\w*|open)\b', evidence
        ):
            fields['door_state'] = 'open'
        elif _DOOR_STATE_RE['uncertain'].search(evidence):
            fields['door_state'] = 'uncertain'
        elif _DOOR_STATE_RE['narrow'].search(evidence) and not re.search(
            r'\b(?:nao|not|isnt)\s+(?:esta\s+|e\s+|is\s+)?(?:estreit\w*|apertad[ao]s?|narrow\w*)\b', evidence
        ):
            fields['door_state'] = 'narrow'

    attempted = (
        ref.side != 'unspecified'
        or ref.proximity != 'unspecified'
        or ref.option is not None
        or ref_anaphora != 'none'
        or ref_state != 'unspecified'
    )
    grounded = (
        fields['side'] != 'unspecified'
        or fields['proximity'] != 'unspecified'
        or fields['option'] is not None
        or fields['anaphora'] != 'none'
        or fields['door_state'] != 'unspecified'
    )
    if not grounded:
        if _ANAPHORA_RE['other'].search(evidence):
            fields['anaphora'] = 'other'
            grounded = True
        elif _ANAPHORA_RE['this'].search(evidence) and (
            not attempted
            or (ref.side == 'front' and side_evidence != evidence)
        ):
            fields['anaphora'] = 'this'
            grounded = True

    # If the model hallucinated side='front' solely because of frontal standoff posture
    # ("fique de frente à porta", "stand in front of the door") and no other selector
    # was given, treat it as an unspecified door rather than rejecting as ungrounded.
    posture_only_front = (
        not grounded
        and ref.side == 'front'
        and ref.proximity == 'unspecified'
        and ref.option is None
        and ref_anaphora == 'none'
        and ref_state == 'unspecified'
        and side_evidence != evidence
    )
    return DoorReference(**fields) if (grounded or not attempted or posture_only_front) else None


@dataclass(frozen=True)
class DoorResolution:
    target_id: str | None
    reply: str
    options: list


def same_scene(old, current):
    a, b = old.get('pose'), current.get('pose')
    identity = all(old.get(k) == current.get(k) for k in ('epoch', 'generation', 'map_id', 'frame_id'))
    return bool(
        identity and a and b and math.hypot(a[0] - b[0], a[1] - b[1]) < .5
        and abs(math.atan2(math.sin(a[2] - b[2]), math.cos(a[2] - b[2]))) < .35
    )


def resolve_door(ref, context, text, *, goal: str | None = None, lang: str | None = None):
    current = door_options(context.get('visible_portals', []))
    pending = context.get('pending_door')
    displayed = context.get('displayed_doors')
    focus = context.get('discourse_focus') or {}
    effective_goal = goal or (pending or {}).get('goal') or 'cross_door'
    effective_lang = lang or (context or {}).get('resolved_reply_language') or 'pt-BR'

    if pending and pending.get('invalidated'):
        prefix = tr(
            effective_lang,
            'A posição ou as observações mudaram desde a pergunta. ',
            'Wheelchair position or observations changed since my question. ',
        )
        if pending.get('memory_valid'):
            visible = {p['id']: p for p in current}
            changes = []
            for previous in pending['options']:
                updated = visible.get(previous['id'])
                old_side = side_label(previous.get('side'), lang=effective_lang) if previous.get('side') in {'left', 'right', 'front'} else None
                if not old_side:
                    continue
                if updated:
                    new_side = side_label(updated['side'], lang=effective_lang)
                    if effective_lang == 'en-US':
                        changes.append(f"Door {previous['option']} that was {old_side} now appears {new_side}")
                    else:
                        changes.append(f"A porta {previous['option']} que antes estava {old_side} parece estar agora {new_side}")
                else:
                    if effective_lang == 'en-US':
                        changes.append(f"Door {previous['option']} that was {old_side} is no longer in view")
                    else:
                        changes.append(f"A porta {previous['option']} que antes estava {old_side} não vejo agora")
            if changes:
                prefix += '; '.join(changes) + '. '
        return DoorResolution(None, question(current, prefix, goal=effective_goal, lang=effective_lang), current)

    if (not pending and displayed and displayed.get('invalidated')
            and (ref.option is not None or getattr(ref, 'anaphora', 'none') != 'none')):
        prefix = tr(
            effective_lang,
            'A posição ou as observações mudaram desde a lista anterior. ',
            'Wheelchair position or observations changed since the previous list. ',
        )
        return DoorResolution(None, question(current, prefix, goal=effective_goal, lang=effective_lang), current)

    valid_displayed = displayed if (displayed and not displayed.get('invalidated') and displayed.get('options')) else None
    live_by_id = {p['id']: p for p in current}
    raw_options = copy.deepcopy(pending['options']) if pending else (copy.deepcopy(valid_displayed['options']) if valid_displayed else current)
    has_displayed_list = bool(pending or valid_displayed)
    if not raw_options or any(p['id'] not in live_by_id for p in raw_options):
        prefix = tr(
            effective_lang,
            'Preciso atualizar as portas observadas. ',
            'I need to refresh the observed doors. ',
        )
        return DoorResolution(None, question(current, prefix, goal=effective_goal, lang=effective_lang), current)

    # Refresh live sensor state/glass flags over stale displayed/pending option metadata
    # without reordering displayed option numbers.
    options = []
    for p in raw_options:
        live = live_by_id.get(p['id'], {})
        merged = {**p, **live, 'option': p['option']}
        if live:
            for flag in ('blocking_surface_measured', 'glass', 'kind', 'needs_frontal_inspection', 'width_m', 'clear_width_m'):
                if flag not in live:
                    merged.pop(flag, None)
        options.append(merged)

    raw_ref = ref
    ref = _ground_reference(raw_ref, text)
    if ref is None:
        # When ONLY ONE live door is visible and the user gave a generic door command without
        # specifying side/option/state, do NOT fail closed into "Qual porta? Vejo 1:" merely
        # because the LLM copied the sole door's world_state metadata (e.g. side/option).
        if len(options) == 1 and getattr(raw_ref, 'anaphora', 'none') != 'other':
            only_door = options[0]
            user_ref = extract_door_reference(text, has_displayed_list=has_displayed_list)
            user_has_selector = bool(
                user_ref.side != 'unspecified'
                or user_ref.option is not None
                or user_ref.door_state != 'unspecified'
                or user_ref.anaphora != 'none'
                or user_ref.proximity != 'unspecified'
            )
            side_matches = raw_ref.side == 'unspecified' or raw_ref.side == only_door.get('side')
            opt_matches = raw_ref.option is None or raw_ref.option == only_door.get('option')
            if not user_has_selector and side_matches and opt_matches:
                ref = DoorReference(reference_text=str(text or '').strip()[:160])
        if ref is None:
            return DoorResolution(None, question(options, goal=effective_goal, lang=effective_lang), options)

    candidates = options
    if ref.option is not None:
        if not has_displayed_list:
            return DoorResolution(None, question(options, goal=effective_goal, lang=effective_lang), options)
        candidates = [p for p in candidates if p['option'] == ref.option]

    if ref.side != 'unspecified':
        exact_side = [p for p in candidates if p['side'] == ref.side]
        if not exact_side and ref.side in {'left', 'right'} and len(candidates) >= 2:
            bearings = [p.get('bearing_deg') for p in candidates]
            if (all(isinstance(b, (int, float)) and math.isfinite(b) for b in bearings)
                    and max(bearings) - min(bearings) >= 12.0
                    and max(bearings) > 0.0 and min(bearings) < 0.0):
                half_plane = [
                    p for p in candidates
                    if (p['bearing_deg'] > 0.0 if ref.side == 'left' else p['bearing_deg'] < 0.0)
                ]
                if len(half_plane) == 1:
                    exact_side = half_plane
        candidates = exact_side

    if ref.door_state != 'unspecified' and candidates:
        if ref.door_state == 'closed':
            candidates = [p for p in candidates if _option_is_closed(p)]
        elif ref.door_state == 'glass':
            glass_cands = [p for p in candidates if _option_is_glass(p)]
            if glass_cands:
                candidates = glass_cands
            else:
                closed_cands = [p for p in candidates if _option_is_closed(p)]
                candidates = closed_cands if len(closed_cands) == 1 else []
        elif ref.door_state == 'open':
            candidates = [
                p for p in candidates
                if p.get('state') in {'open_measured', 'open_confirmed', 'open'} and not p.get('blocking_surface_measured')
            ]
        elif ref.door_state == 'uncertain':
            candidates = [
                p for p in candidates
                if p.get('state') == 'opening_uncertain' and not p.get('blocking_surface_measured')
            ]
        elif ref.door_state == 'narrow':
            candidates = [p for p in candidates if _option_is_narrow(p)]

    if ref.anaphora == 'other':
        excluded = set((pending or {}).get('excluded_ids') or ())
        if (pending or {}).get('last_target_id'):
            excluded.add(pending['last_target_id'])
        if not focus.get('invalidated'):
            excluded.update(focus.get('rejected_door_ids') or ())
            if focus.get('last_target_door_id'):
                excluded.add(focus['last_target_door_id'])
        if not excluded:
            return DoorResolution(None, question(options, goal=effective_goal, lang=effective_lang), options)
        candidates = [p for p in candidates if p['id'] not in excluded]
        if len(candidates) != 1:
            return DoorResolution(None, question(options, goal=effective_goal, lang=effective_lang), options)
    elif ref.anaphora == 'this' and len(candidates) > 1:
        salient = None if focus.get('invalidated') else (
            focus.get('salient_door_id') or focus.get('last_target_door_id')
        )
        if salient:
            matched = [p for p in candidates if p['id'] == salient]
            if len(matched) == 1:
                candidates = matched

    if ref.proximity != 'unspecified' and len(candidates) > 1:
        if all(isinstance(p.get('distance_m'), (float, int)) and math.isfinite(p['distance_m']) for p in candidates):
            ranked = sorted(candidates, key=lambda p: p['distance_m'], reverse=ref.proximity == 'farthest')
            if abs(ranked[0]['distance_m'] - ranked[1]['distance_m']) + 1e-9 >= TIE_BREAK_M:
                candidates = ranked[:1]

    if len(candidates) != 1:
        missing_side_prefix = ''
        if not candidates and ref.side != 'unspecified' and len(options) == 1:
            side_str = side_label(ref.side, lang=effective_lang)
            missing_side_prefix = tr(
                effective_lang,
                f'Não vejo nenhuma porta {side_str} no momento. ',
                f'I do not see any door {side_str} right now. ',
            )
        return DoorResolution(
            None,
            question(options, missing_side_prefix, goal=effective_goal, lang=effective_lang),
            options,
        )

    selected = candidates[0]
    if effective_goal == 'approach_door':
        reply = tr(
            effective_lang,
            'Solicitar aproximação frontal segura à porta observada.',
            'Requesting a safe frontal standoff position in front of the observed door.',
        )
    else:
        reply = tr(
            effective_lang,
            'Solicitar travessia da porta observada.',
            'Requesting crossing of the observed door.',
        )
    return DoorResolution(selected['id'], reply, [])


class DoorDialogues:
    """Per-browser pending goals; no global conversation shared between users.

    One inference per conversation, 64 conversations, 90-second pending lifetime.
    Snapshots are invalidated on motion epoch/map/generation/pose change. Inference
    holds no ROS lock and stopping remains independent of this component.
    """
    def __init__(self, *, clock=time.monotonic, capacity=64, ttl=90., goal='cross_door'):
        self.clock, self.capacity, self.ttl = clock, capacity, ttl
        self.goal = goal
        self.lock = threading.Lock()
        self.entries = {}

    def _ensure_entry(self, key, now):
        for k in list(self.entries):
            if not self.entries[k]['busy'] and now - self.entries[k]['touched'] > 600:
                del self.entries[k]
        if key not in self.entries:
            if len(self.entries) >= self.capacity:
                idle = [k for k, e in self.entries.items() if not e['busy']]
                if not idle:
                    return None
                del self.entries[min(idle, key=lambda k: self.entries[k]['touched'])]
            self.entries[key] = dict(
                busy=False, pending=None, displayed=None,
                last_target_id=None, excluded_ids=[], target_scene=None, target_at=None,
                salient_id=None, touched=now,
            )
        return self.entries[key]

    def _scene_valid(self, old, at, scene, now):
        if not old or at is None or not scene:
            return False, False
        age = now - at
        memory_valid = (0 <= age <= self.ttl and all(
            old.get(k) == scene.get(k) and old.get(k) is not None
            for k in ('epoch', 'generation', 'map_id', 'frame_id')))
        valid = memory_valid and same_scene(old, scene)
        return bool(valid), bool(memory_valid)

    def begin(self, key, scene):
        if not key:
            return None, None
        with self.lock:
            now = self.clock()
            entry = self._ensure_entry(key, now)
            if entry is None:
                return False, None
            if entry['busy']:
                return False, None
            ticket = object()
            entry['busy'] = ticket
            entry['touched'] = now
            pending = entry['pending']
            if not pending:
                return ticket, None
            valid, memory_valid = self._scene_valid(pending['scene'], pending['at'], scene, now)
            payload = {
                'goal': pending.get('goal') or self.goal,
                'options': copy.deepcopy(pending['options']),
                'invalidated': not valid,
                'memory_valid': memory_valid,
            }
            if valid:
                target_valid, _ = self._scene_valid(entry.get('target_scene'), entry.get('target_at'), scene, now)
                if target_valid:
                    if entry.get('last_target_id'):
                        payload['last_target_id'] = entry['last_target_id']
                    if entry.get('excluded_ids'):
                        payload['excluded_ids'] = list(entry['excluded_ids'])
            return ticket, payload

    def finish(self, key, ticket, *, options=None, scene=None, clear=False, goal=None):
        if not key or ticket is None or ticket is False:
            return
        with self.lock:
            entry = self.entries.get(key)
            if not entry or entry['busy'] is not ticket:
                return
            entry['busy'] = False
            now = self.clock()
            entry['touched'] = now
            if clear:
                # Clear only the pending question; preserve scene-gated spatial salience
                # (salient_id, last_target_id, excluded_ids) so follow-up anaphora works!
                entry['pending'] = None
            elif options:
                entry['pending'] = {
                    'goal': goal or self.goal,
                    'options': copy.deepcopy(options),
                    'scene': copy.deepcopy(scene),
                    'at': now,
                }
                entry['displayed'] = {'options': copy.deepcopy(options), 'scene': copy.deepcopy(scene), 'at': now}
                if len(options) == 1:
                    entry['salient_id'] = options[0]['id']
                else:
                    target_valid, _ = self._scene_valid(entry.get('target_scene'), entry.get('target_at'), scene, now)
                    if not target_valid or entry.get('salient_id') not in {o['id'] for o in options}:
                        entry['salient_id'] = None

    def record_displayed(self, key, options, scene):
        """Store numbered displayed items in discourse focus without holding busy lock."""
        if not key or not options or not scene:
            return
        with self.lock:
            now = self.clock()
            entry = self._ensure_entry(key, now)
            if entry is None:
                return
            entry['displayed'] = {'options': copy.deepcopy(options), 'scene': copy.deepcopy(scene), 'at': now}
            if len(options) == 1:
                entry['salient_id'] = options[0]['id']
            else:
                target_valid, _ = self._scene_valid(entry.get('target_scene'), entry.get('target_at'), scene, now)
                if not target_valid or entry.get('salient_id') not in {o['id'] for o in options}:
                    entry['salient_id'] = None
            entry['touched'] = now

    def update_pending(self, key, *, options=None, scene=None, clear=False, attempted_id=None, goal=None):
        """Atomically update pending options & attempted/refused target even during concurrent chat."""
        if not key:
            return
        with self.lock:
            now = self.clock()
            entry = self._ensure_entry(key, now)
            if entry is None:
                return
            entry['touched'] = now
            if attempted_id and scene:
                target_valid, _ = self._scene_valid(entry.get('target_scene'), entry.get('target_at'), scene, now)
                if not target_valid:
                    entry['excluded_ids'] = []
                entry['last_target_id'] = attempted_id
                entry['salient_id'] = attempted_id
                if attempted_id not in entry['excluded_ids']:
                    entry['excluded_ids'].append(attempted_id)
                entry['excluded_ids'] = entry['excluded_ids'][-6:]
                entry['target_scene'] = copy.deepcopy(scene)
                entry['target_at'] = now
            if clear:
                entry['pending'] = None
                return
            if options and scene:
                prev_goal = (entry.get('pending') or {}).get('goal')
                entry['pending'] = {
                    'goal': goal or prev_goal or self.goal,
                    'options': copy.deepcopy(options),
                    'scene': copy.deepcopy(scene),
                    'at': now,
                }
                entry['displayed'] = {'options': copy.deepcopy(options), 'scene': copy.deepcopy(scene), 'at': now}
                if len(options) == 1:
                    entry['salient_id'] = options[0]['id']
                elif not attempted_id:
                    target_valid, _ = self._scene_valid(entry.get('target_scene'), entry.get('target_at'), scene, now)
                    if not target_valid or entry.get('salient_id') not in {o['id'] for o in options}:
                        entry['salient_id'] = None

    def record_target(self, key, target_id, scene, *, rejected=False):
        """Record a uniquely referenced/attempted entity for same-scene anaphora."""
        if not key or not target_id or not scene:
            return
        with self.lock:
            now = self.clock()
            entry = self._ensure_entry(key, now)
            if entry is None:
                return
            entry['touched'] = now
            target_valid, _ = self._scene_valid(entry.get('target_scene'), entry.get('target_at'), scene, now)
            if not target_valid:
                entry['excluded_ids'] = []
            entry['last_target_id'] = target_id
            # Keep salient_id even on rejected/closed doors so "fique na frente dela" / "in front of it"
            # resolves to the discussed door while "a outra" / "the other one" excludes excluded_ids!
            entry['salient_id'] = target_id
            if rejected and target_id not in entry['excluded_ids']:
                entry['excluded_ids'].append(target_id)
                entry['excluded_ids'] = entry['excluded_ids'][-6:]
            entry['target_scene'] = copy.deepcopy(scene)
            entry['target_at'] = now

    def discourse_context(self, key, scene):
        """Return scene-validated displayed options and focus for anaphora resolution."""
        if not key:
            return {}
        with self.lock:
            entry = self.entries.get(key)
            if not entry:
                return {}
            now = self.clock()
            result = {}
            displayed = entry.get('displayed')
            if displayed:
                valid, memory_valid = self._scene_valid(displayed['scene'], displayed['at'], scene, now)
                result['displayed'] = {
                    'options': copy.deepcopy(displayed['options']),
                    'invalidated': not valid,
                    'memory_valid': memory_valid,
                }
                if valid and entry.get('salient_id'):
                    result['salient_id'] = entry['salient_id']
            target_valid, _ = self._scene_valid(entry.get('target_scene'), entry.get('target_at'), scene, now)
            if target_valid:
                if entry.get('last_target_id'):
                    result['last_target_id'] = entry['last_target_id']
                if entry.get('excluded_ids'):
                    result['excluded_ids'] = list(entry['excluded_ids'])
                if entry.get('salient_id'):
                    result['salient_id'] = entry['salient_id']
            return result
