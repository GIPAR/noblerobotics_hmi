"""Conservative distance parsing: a number must never disappear into a default."""
import difflib
import re
import unicodedata

MAX_DISTANCE_M = 10.0

def linear_distance(text: str) -> float:
    text = ''.join(c for c in unicodedata.normalize('NFD', text.lower())
                   if unicodedata.category(c) != 'Mn')
    words = {'um':1, 'uma':1, 'dois':2, 'duas':2, 'tres':3, 'quatro':4,
             'cinco':5, 'seis':6, 'sete':7, 'oito':8, 'nove':9, 'dez':10,
             'vinte':20, 'quarenta':40}
    for word, number in words.items():
        text = re.sub(r'\b'+word+r'\b', str(number), text)
    numeric = r'[+-]?(?:\d+(?:[.,]\d+)?|[.,]\d+)'
    numbers = re.findall(r'(?<!\w)'+numeric, text)
    if not numbers:
        if re.search(r'\b(?:metr\w*|centimetr\w*|[ck]?m)\b', text):
            raise ValueError('Não consegui ler a quantidade. Use um número, por exemplo: ande 5 metros para frente.')
        return 1.0
    if len(numbers) != 1:
        raise ValueError('Há mais de uma medida. Envie um movimento por vez, por exemplo: ande 5 metros para frente.')
    match = re.search(r'(?<!\w)('+numeric+r')\s*([a-z]+)\b', text)
    if not match:
        raise ValueError('Informe a unidade da distância, por exemplo: ande 5 metros para frente.')
    value = float(match[1].replace(',', '.')); unit = match[2]
    # Handles the actual typo "metriosa" without losing the explicit five.
    if unit in {'cm', 'centimetro', 'centimetros'}:
        value /= 100
    elif unit not in {'m','metro','metros'} and not (
        unit.startswith('metr') and difflib.SequenceMatcher(None,unit,'metros').ratio() >= .7):
        raise ValueError('Não reconheci a unidade. Use metros ou centímetros; nenhum movimento foi enviado.')
    if not 0 < value <= MAX_DISTANCE_M:
        raise ValueError(f'Distância de {value:g} m fora do intervalo permitido: maior que zero e até {MAX_DISTANCE_M:g} m. Nenhum movimento enviado.')
    return value
