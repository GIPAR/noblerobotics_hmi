"""Create the v7 chapter from recorded evidence; no simulator mutations."""
from pathlib import Path
import json,re
import markdown
ROOT=Path(__file__).resolve().parents[2]
docs=ROOT/'docs';evidence=docs/'evidence/semantic-v7'
text=(docs/'nara-topologia-visual-v7.md').read_text()
tests=(evidence/'tests.txt').read_text();count=int(re.search(r'Ran (\d+) tests',tests).group(1))
if not tests.rstrip().endswith('OK'):raise RuntimeError('Tests failed')
browser=json.loads((evidence/'browser.json').read_text())
if browser['errors'] or browser['motion_requests']:raise RuntimeError('Browser verification failed')
text=re.sub(r'Foram executados \d+ testes',f'Foram executados {count} testes',text)
(docs/'nara-topologia-visual-v7.md').write_text(text)
figure='<figure><img src="evidence/semantic-v7/interface-overview.png" alt="Mapa com poucos nomes visíveis e pontos de observação"><figcaption>Verificação da interface: dois nomes na visão geral; descrições continuam disponíveis nos pontos. Captura feita durante a investigação, antes da conservação da síntese diante de novas imagens sem objetos.</figcaption></figure>'
text=text.replace('## 7. Evidências',figure+'\n\n## 7. Evidências')
text+='\n<div class="appendix"><h1>Histórico: relatório v6</h1><p>A descrição v7 prevalece para cômodos, portas e apresentação dos marcadores. Os capítulos seguintes documentam versões anteriores, seus ensaios e limitações.</p></div>'
previous=(docs/'relatorio-nara-mapeamento-3d-v6.html').read_text()
css=re.search(r'<style>(.*?)</style>',previous,re.S).group(1)
css+='\npre{white-space:pre-wrap;overflow-wrap:anywhere} code{overflow-wrap:anywhere} table{font-size:9pt} figure{break-inside:avoid} figure img{max-height:130mm;max-width:100%;object-fit:contain}'
body=markdown.markdown(text,extensions=['tables','fenced_code'])
(docs/'relatorio-nara-mapeamento-3d-v7.html').write_text(f'<!doctype html><html lang="pt-BR"><head><meta charset="utf-8"><title>NARA PIBIC · v7</title><style>{css}</style></head><body>{body}</body></html>')
print(f'Chapter ready: {count} tests; overview {browser["overview_labels"]["total"]} labels.')
