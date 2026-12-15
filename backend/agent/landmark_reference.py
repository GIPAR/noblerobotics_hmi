"""Resolve an object description against sensor-derived landmarks, never coordinates."""
import copy
import math
import re
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field
from backend.agent.door_dialogue import DoorReference, _ground_reference, normalized
from backend.agent.locale import tr


_QUALIFIER_WORDS = frozenset({
    'livre', 'livres', 'vazia', 'vazias', 'vazio', 'vazios',
    'desocupada', 'desocupadas', 'desocupado', 'desocupados',
    'disponivel', 'disponiveis', 'acessivel', 'acessiveis',
    'free', 'empty', 'unoccupied', 'available', 'open', 'accessible', 'vacant', 'clear',
})

# Cross-lingual lexical equivalence ONLY for identical physical object classes
# (e.g. EN 'table' <-> PT 'mesa'; never conflates 'banco'/'bench' with 'mesa').
_BILINGUAL_CLASS_MAP = {
    'table': 'mesa',
    'chair': 'cadeira',
    'bench': 'banco',
    'stool': 'banco',
    'panel': 'painel',
    'water fountain': 'bebedouro',
    'drinking fountain': 'bebedouro',
    'fountain': 'bebedouro',
    'couch': 'sofa',
    'trash can': 'lixeira',
    'bin': 'lixeira',
    'elevator': 'elevador',
    'lift': 'elevador',
    'ramp': 'rampa',
    'counter': 'balcao',
}


class LandmarkReference(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    label: str = Field(min_length=1, max_length=80,
        description='Rótulo ou alias observado no contexto. Não use um ID nem coordenadas. Nomes podem ser hipóteses.')
    side: Literal['unspecified', 'left', 'right', 'front'] = Field(
        default='unspecified',
        description='Lado explicitamente pedido para identificar QUAL objeto. Use unspecified se a pessoa só pedir uma vaga acessível ou livre junto dele.')
    proximity: Literal['unspecified', 'nearest', 'farthest'] = Field(
        default='unspecified',
        description='Qual objeto, quando a pessoa disser o mais próximo ou o mais distante. Use unspecified em outros pedidos.')
    option: int | None = Field(
        default=None, ge=1, le=6,
        description='Número ou ordinal da lista exibida de objetos (primeira=1, segunda=2). null quando não escolheu por número.')
    anaphora: Literal['none', 'this', 'other'] = Field(
        default='none',
        description="Referência anafórica na mensagem atual: 'this' para essa/esta/aquela/mesma; 'other' para a outra/diferente; 'none' caso contrário.")
    reference_text: str = Field(default='', max_length=160,
        description='Trecho exato da fala atual que identifica o objeto. Não acrescente uma direção deduzida do mapa.')


def _canonical_label(value: str) -> str:
    tokens = [tok for tok in re.findall(r'\w+', normalized(value)) if tok not in _QUALIFIER_WORDS]
    if not tokens:
        tokens = re.findall(r'\w+', normalized(value))
    singular = [tok[:-1] if len(tok) >= 4 and tok.endswith('s') and not tok.endswith('ss') else tok for tok in tokens]
    joined = ' '.join(singular)
    if joined in _BILINGUAL_CLASS_MAP:
        return _BILINGUAL_CLASS_MAP[joined]
    mapped = [_BILINGUAL_CLASS_MAP.get(tok, tok) for tok in singular]
    return ' '.join(mapped)


def matches_landmark_label(landmark: dict, query_label: str) -> bool:
    """Match an observed landmark by exact or normalized/singular observed label or alias."""
    raw_query = normalized(query_label).strip()
    canon_query = _canonical_label(query_label)
    if not raw_query:
        return False
    observed = [landmark.get('label', ''), *(landmark.get('label_aliases') or ())]
    for item in observed:
        if not isinstance(item, str) or not item.strip():
            continue
        if normalized(item).strip() == raw_query:
            return True
        if canon_query and _canonical_label(item) == canon_query:
            return True
    return False


def _landmark_side(landmark: dict) -> str | None:
    explicit = landmark.get('side')
    if explicit in {'left', 'right', 'front'}:
        return explicit
    b = landmark.get('bearing_deg')
    if not isinstance(b, (float, int)) or isinstance(b, bool) or not math.isfinite(b):
        return None
    return 'left' if b > 15 else 'right' if b < -15 else 'front'


def landmark_options(landmarks: list[dict]) -> list[dict]:
    """Produce numbered disambiguation options for observed landmarks."""
    def sort_key(item):
        b = item.get('bearing_deg')
        d = item.get('distance_m')
        has_b = isinstance(b, (int, float)) and not isinstance(b, bool) and math.isfinite(b)
        has_d = isinstance(d, (int, float)) and not isinstance(d, bool) and math.isfinite(d)
        return (0 if has_b else 1, -float(b) if has_b else 0.0, float(d) if has_d else float('inf'))

    result = []
    for item in sorted(landmarks, key=sort_key)[:6]:
        entry = {
            'id': item['id'],
            'option': len(result) + 1,
            'label': item.get('label', ''),
            'side': _landmark_side(item),
            'distance_m': item.get('distance_m'),
            'bearing_deg': item.get('bearing_deg'),
        }
        result.append(entry)
    return result


def landmark_question(label: str, options: list[dict], prefix: str = '', *, lang: str = 'pt-BR') -> str:
    if not options:
        return prefix + tr(
            lang,
            'Ainda não tenho esse objeto localizado. Posso observar a câmera para atualizar o mapa.',
            'I do not have that object localized yet. I can check the camera to update the map.',
        )
    side_labels = (
        {'left': 'on the left', 'right': 'on the right', 'front': 'ahead'}
        if lang == 'en-US'
        else {'left': 'à esquerda', 'right': 'à direita', 'front': 'à frente'}
    )
    choices = []
    for opt in options:
        parts = []
        side = side_labels.get(opt.get('side'))
        if side:
            parts.append(side)
        distance = opt.get('distance_m')
        if isinstance(distance, (int, float)) and not isinstance(distance, bool) and math.isfinite(distance):
            parts.append(f'at {distance:.1f} m' if lang == 'en-US' else f'a {distance:.1f} m')
        desc = ', '.join(parts) if parts else opt.get('label') or ('observed' if lang == 'en-US' else 'observado')
        choices.append(f"{opt['option']}: {desc}")
    if lang == 'en-US':
        return (
            prefix
            + f'Which {label} would you like to reach? I see {len(options)}: '
            + '; '.join(choices)
            + '. Tell me the side, the option number, or whether it is the nearest or farthest one.'
        )
    return (
        prefix
        + f'Qual {label} você quer alcançar? Vejo {len(options)}: '
        + '; '.join(choices)
        + '. Informe o lado, o número ou se é a mais próxima ou a mais distante.'
    )


def resolve_landmark(ref, context, text):
    # Labels come from observed context. Class equivalence belongs to perception,
    # rather than a catalogue of language commands or simulator inventories.
    lang = (context or {}).get('resolved_reply_language') or 'pt-BR'
    all_landmarks = list(context.get('landmarks', []))
    live_by_id = {p['id']: p for p in all_landmarks if 'id' in p}
    pending = context.get('pending_landmark')
    displayed = context.get('displayed_landmarks')
    focus = context.get('discourse_focus') or {}

    if pending:
        expected = [p['id'] for p in pending.get('options', []) if 'id' in p]
        if pending.get('invalidated') or not expected or not set(expected).issubset(live_by_id):
            return None, tr(
                lang,
                'As observações ou a posição mudaram desde a pergunta. Faça um novo pedido com o objeto desejado.',
                'Observations or wheelchair position changed since my question. Please repeat which object you want.',
            )
        options = []
        for idx, opt in enumerate(pending['options'], 1):
            live = live_by_id[opt['id']]
            merged = {**live, 'option': opt.get('option', idx), 'side': opt.get('side') or _landmark_side(live)}
            options.append(merged)
        has_displayed_list = True
    else:
        if (displayed and displayed.get('invalidated')
                and (getattr(ref, 'option', None) is not None or getattr(ref, 'anaphora', 'none') != 'none')):
            return None, tr(
                lang,
                'As observações ou a posição mudaram desde a lista anterior. Faça um novo pedido com o objeto desejado.',
                'Observations or wheelchair position changed since the previous list. Please repeat which object you want.',
            )
        valid_displayed = displayed if (displayed and not displayed.get('invalidated') and displayed.get('options')) else None
        matched_live = [p for p in all_landmarks if matches_landmark_label(p, ref.label)]
        if valid_displayed and all(opt['id'] in live_by_id for opt in valid_displayed['options']):
            displayed_matched = [
                {**live_by_id[opt['id']], 'option': opt.get('option', idx), 'side': opt.get('side') or _landmark_side(live_by_id[opt['id']])}
                for idx, opt in enumerate(valid_displayed['options'], 1)
                if matches_landmark_label(live_by_id[opt['id']], ref.label)
            ]
            if displayed_matched:
                options = displayed_matched
                has_displayed_list = True
            else:
                options = landmark_options(matched_live)
                has_displayed_list = False
        else:
            options = landmark_options(matched_live)
            has_displayed_list = False

    if not options:
        return None, tr(
            lang,
            'Ainda não tenho esse objeto localizado nessa direção. Posso observar a câmera para atualizar o mapa.',
            'I do not have that object localized in that direction yet. I can check the camera to update the map.',
        )

    grounded = _ground_reference(
        DoorReference(
            side=ref.side,
            proximity=ref.proximity,
            option=getattr(ref, 'option', None),
            anaphora=getattr(ref, 'anaphora', 'none'),
            reference_text=ref.reference_text,
        ),
        text,
    )
    if grounded is None:
        return None, landmark_question(ref.label, options, lang=lang)

    candidates = copy.deepcopy(options)
    if grounded.option is not None:
        if not has_displayed_list:
            return None, landmark_question(ref.label, options, lang=lang)
        candidates = [p for p in candidates if p.get('option') == grounded.option]
    if grounded.side != 'unspecified':
        candidates = [p for p in candidates if _landmark_side(p) == grounded.side]
    if grounded.anaphora == 'other':
        excluded = set((pending or {}).get('excluded_ids') or ())
        if (pending or {}).get('last_target_id'):
            excluded.add(pending['last_target_id'])
        if not focus.get('invalidated'):
            excluded.update(focus.get('rejected_landmark_ids') or ())
            if focus.get('last_target_landmark_id'):
                excluded.add(focus['last_target_landmark_id'])
        if not excluded:
            return None, landmark_question(ref.label, options, lang=lang)
        candidates = [p for p in candidates if p['id'] not in excluded]
        if len(candidates) != 1:
            return None, landmark_question(ref.label, options, lang=lang)
    elif grounded.anaphora == 'this' and len(candidates) > 1:
        salient = None if focus.get('invalidated') else focus.get('salient_landmark_id')
        if salient:
            matched = [p for p in candidates if p['id'] == salient]
            if len(matched) == 1:
                candidates = matched
    if grounded.proximity != 'unspecified' and len(candidates) > 1:
        if all(isinstance(p.get('distance_m'), (float, int)) and math.isfinite(p['distance_m']) for p in candidates):
            ranked = sorted(candidates, key=lambda p: p['distance_m'], reverse=grounded.proximity == 'farthest')
            if abs(ranked[0]['distance_m'] - ranked[1]['distance_m']) >= .4:
                candidates = ranked[:1]
    if len(candidates) == 1:
        return candidates[0]['id'], ''
    if not candidates:
        return None, tr(
            lang,
            'Ainda não tenho esse objeto localizado nessa direção. Posso observar a câmera para atualizar o mapa.',
            'I do not have that object localized in that direction yet. I can check the camera to update the map.',
        )
    return None, landmark_question(ref.label, options, lang=lang)
