"""Conservative distance parsing: a number must never disappear into a default."""
import difflib
import re
import unicodedata

MAX_DISTANCE_M = 20.0

def linear_distance(text: str) -> float:
    text = ''.join(c for c in unicodedata.normalize('NFD', text.lower())
                   if unicodedata.category(c) != 'Mn')
    text = re.sub(r'\b(?:um\s+metro\s+e\s+meio|one\s+and\s+a\s+half\s+met(?:er|re)s?)\b', '1.5 metros', text)
    text = re.sub(r'\b(?:meio\s+metro|half\s+a\s+met(?:er|re))\b', '0.5 metros', text)
    words = {
        'um': 1, 'uma': 1, 'dois': 2, 'duas': 2, 'tres': 3, 'quatro': 4,
        'cinco': 5, 'seis': 6, 'sete': 7, 'oito': 8, 'nove': 9, 'dez': 10,
        'onze': 11, 'doze': 12, 'treze': 13, 'quatorze': 14, 'catorze': 14,
        'quinze': 15, 'dezesseis': 16, 'dezessete': 17, 'dezoito': 18, 'dezenove': 19,
        'vinte': 20, 'trinta': 30, 'quarenta': 40, 'cinquenta': 50,
        'one': 1, 'two': 2, 'three': 3, 'four': 4, 'five': 5,
        'six': 6, 'seven': 7, 'eight': 8, 'nine': 9, 'ten': 10,
        'eleven': 11, 'twelve': 12, 'thirteen': 13, 'fourteen': 14, 'fifteen': 15,
        'sixteen': 16, 'seventeen': 17, 'eighteen': 18, 'nineteen': 19, 'twenty': 20,
        'thirty': 30, 'forty': 40, 'fifty': 50,
    }
    unit_lookahead = r'(?=\s*(?:metr\w*|meter\w*|centimetr\w*|centimeter\w*|mtrs?\b|cm\b|m\b))'
    for word, number in words.items():
        # 'uma andadinha de 2 metros' / '2 meters toward that one' contain one measurement, not two.
        suffix = unit_lookahead if word in {'um', 'uma', 'one'} else ''
        text = re.sub(r'\b' + word + r'\b' + suffix, str(number), text)
    numeric = r'[+-]?(?:\d+(?:[.,]\d+)?|[.,]\d+)'
    numbers = re.findall(r'(?<!\w)' + numeric, text)
    if not numbers:
        if re.search(r'\b(?:metr\w*|meter\w*|centimetr\w*|centimeter\w*|mtrs?|[ck]?m)\b', text):
            raise ValueError('Não consegui ler a quantidade. Use um número, por exemplo: ande 5 metros para frente.')
        return 1.0
    if len(numbers) != 1:
        raise ValueError('Há mais de uma medida. Envie um movimento por vez, por exemplo: ande 5 metros para frente.')
    match = re.search(r'(?<!\w)(' + numeric + r')\s*([a-z]+)\b', text)
    if not match:
        raise ValueError('Informe a unidade da distância, por exemplo: ande 5 metros para frente.')
    value = float(match[1].replace(',', '.')); unit = match[2]
    # Handles PT-BR & EN units plus typos like "metriosa" without losing the explicit number.
    if unit in {'cm', 'centimetro', 'centimetros', 'centimeter', 'centimeters', 'centimetre', 'centimetres'} or (
        unit.startswith(('centimetr', 'centimeter'))
        and max(
            difflib.SequenceMatcher(None, unit, 'centimetros').ratio(),
            difflib.SequenceMatcher(None, unit, 'centimeters').ratio(),
        ) >= .75
    ):
        value /= 100
    elif unit not in {'m', 'metro', 'metros', 'meter', 'meters', 'metre', 'metres', 'mtr', 'mtrs'} and not (
        unit.startswith(('metr', 'meter'))
        and max(
            difflib.SequenceMatcher(None, unit, 'metros').ratio(),
            difflib.SequenceMatcher(None, unit, 'meters').ratio(),
        ) >= .7
    ):
        raise ValueError('Não reconheci a unidade. Use metros ou centímetros; nenhum movimento foi enviado.')
    if not 0 < value <= MAX_DISTANCE_M:
        raise ValueError(f'Distância de {value:g} m fora do intervalo permitido: maior que zero e até {MAX_DISTANCE_M:g} m. Nenhum movimento enviado.')
    return value
