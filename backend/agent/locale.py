"""Deterministic sub-millisecond bilingual (pt-BR / en-US / auto) locale resolver.

Zero LLM calls, zero external dependencies, and strict backwards compatibility:
ambiguous or language-neutral inputs ('1', '2', 'ok', 'stop') inherit the
session's active language (defaulting to 'pt-BR').
"""
from __future__ import annotations

import os
import re
import unicodedata
from typing import Literal

LangCode = Literal['pt-BR', 'en-US']
LangMode = Literal['auto', 'pt-BR', 'en-US']

_SWITCH_TO_EN_RE = re.compile(
    r'\b(?:'
    r'switch\s+to\s+english|speak\s+(?:in\s+)?english|talk\s+(?:to\s+me\s+)?in\s+english|'
    r'answer\s+in\s+english|reply\s+in\s+english|in\s+english\s+please|english\s+mode|'
    r'fal[ae]\w*\s+(?:comigo\s+)?(?:em\s+)?ingles|mud[ae]\w*\s+para\s+(?:o\s+)?ingles|'
    r'muda\s+pro\s+ingles|respond[ae]\w*\s+em\s+ingles|em\s+ingles\s+por\s+favor'
    r')\b',
    re.IGNORECASE,
)

_SWITCH_TO_PT_RE = re.compile(
    r'\b(?:'
    r'switch\s+to\s+portuguese|speak\s+(?:in\s+)?portuguese|talk\s+(?:to\s+me\s+)?in\s+portuguese|'
    r'answer\s+in\s+portuguese|reply\s+in\s+portuguese|in\s+portuguese\s+please|portuguese\s+mode|'
    r'fal[ae]\w*\s+(?:comigo\s+)?(?:em\s+)?portugues|mud[ae]\w*\s+para\s+(?:o\s+)?portugues|'
    r'muda\s+pro\s+portugues|volt[ae]\w*\s+(?:para\s+o|pro)\s+portugues|'
    r'respond[ae]\w*\s+em\s+portugues|em\s+portugues\s+por\s+favor'
    r')\b',
    re.IGNORECASE,
)

_PT_DIACRITICS_RE = re.compile(r'[ãõçáéíóúâêôàü]', re.IGNORECASE)

_EN_LEXICON_RE = re.compile(
    r'\b(?:'
    r'the|please|door|doors|doorway|left|right|front|ahead|straight|forward|backward|reverse|'
    r'turn|rotate|move|walk|drive|stand|park|approach|cross|through|open|closed|shut|glass|'
    r'table|tables|chair|wheelchair|where|what|why|how|many|can|could|would|you|your|with|'
    r'without|help|handle|other|another|this|that|nearest|closest|farthest|furthest|'
    r'first|second|third|fourth|fifth|cancel|never|dont|halt|freeze|brake|emergency|'
    r'meter|meters|metre|metres|centimeter|centimeters'
    r')\b',
    re.IGNORECASE,
)

_PT_LEXICON_RE = re.compile(
    r'\b(?:'
    r'porta|portas|esquerda|esuqerda|esqurda|direita|direta|frente|fertente|frete|tras|'
    r'virar|vire|gire|girar|ande|andar|avance|avancar|recue|recuar|volte|voltar|'
    r'passe|passar|atravess\w*|aproxim\w*|fique|ficar|encost\w*|fechad\w*|fexad\w*|abert\w*|'
    r'vidro|mesa|mesas|cadeira|onde|quantas|quais|quanto|voce|vc|pode|poderia|ajuda|auxilio|'
    r'puxador|macaneta|outra|outras|essa|esta|aquela|dela|nessa|primeira|segunda|terceira|'
    r'cancela\w*|desist\w*|deixa|pare|parar|frear|socorro|emergencia|metro|metros|centimetros|'
    r'nao|entao|pela|para|ate'
    r')\b',
    re.IGNORECASE,
)


def _fold_ascii(text: str) -> str:
    nfd = unicodedata.normalize('NFD', (text or '').casefold())
    cleaned = ''.join(ch for ch in nfd if unicodedata.category(ch) != 'Mn')
    cleaned = cleaned.replace("'", '')
    return ' '.join(cleaned.split())


def normalize_lang_mode(mode: str | None = None) -> LangMode:
    """Normalize explicit mode or NARA_LANGUAGE_MODE env var into 'auto'|'pt-BR'|'en-US'."""
    raw = mode if mode is not None else os.getenv('NARA_LANGUAGE_MODE', 'auto')
    if not isinstance(raw, str):
        return 'auto'
    token = raw.strip().lower().replace('_', '-')
    if token in {'pt', 'pt-br', 'ptbr', 'portuguese', 'portugues'}:
        return 'pt-BR'
    if token in {'en', 'en-us', 'enus', 'en-gb', 'english', 'ingles'}:
        return 'en-US'
    return 'auto'


def resolve_turn_language(
    user_input: str,
    *,
    mode: LangMode | str | None = None,
    session_lang: LangCode = 'pt-BR',
) -> tuple[LangCode, bool]:
    """Return (resolved_lang, explicit_mode_switch) in < 0.05 ms with zero LLM calls."""
    effective_mode = normalize_lang_mode(mode)
    fallback: LangCode = 'en-US' if session_lang == 'en-US' else 'pt-BR'
    if not isinstance(user_input, str) or not user_input.strip():
        return (effective_mode if effective_mode in ('pt-BR', 'en-US') else fallback), False

    folded = _fold_ascii(user_input)
    if _SWITCH_TO_EN_RE.search(folded):
        return 'en-US', True
    if _SWITCH_TO_PT_RE.search(folded):
        return 'pt-BR', True

    if effective_mode == 'pt-BR':
        return 'pt-BR', False
    if effective_mode == 'en-US':
        return 'en-US', False

    pt_score = len(_PT_LEXICON_RE.findall(folded)) + (2 if _PT_DIACRITICS_RE.search(user_input) else 0)
    en_score = len(_EN_LEXICON_RE.findall(folded))
    if en_score > pt_score:
        return 'en-US', False
    if pt_score > en_score:
        return 'pt-BR', False
    return fallback, False


def tr(lang: str | None, pt_text: str, en_text: str) -> str:
    """Select localized deterministic template ('pt-BR' default)."""
    return en_text if lang == 'en-US' else pt_text
