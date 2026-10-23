"""Generate the v5 chapter from saved evidence; never commands the robot."""
import html
import json
from pathlib import Path
import re

import markdown
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

REPO=Path(__file__).resolve().parents[2]
DOCS=REPO/'docs'
EVIDENCE=DOCS/'evidence/reset-v5'


def figure(path, caption):
    return f'<figure><img src="{path}" alt="{html.escape(caption)}"><figcaption>{html.escape(caption)}</figcaption></figure>'


def build():
    trial=json.loads((EVIDENCE/'exploration.json').read_text())
    browser=json.loads((EVIDENCE/'browser.json').read_text())
    if browser['reset']['status']!='done':raise ValueError('Reset ainda não verificado')
    last=trial[-1];stats=last['exploration']
    fig,ax=plt.subplots(figsize=(7,3.8),constrained_layout=True)
    ax.plot([p['pose'][0] for p in trial],[p['pose'][1] for p in trial],'-o',color='#09798d',markersize=2)
    ax.set(xlabel='X na odometria (m)',ylabel='Y na odometria (m)',title='Trajetória amostrada no ensaio de exploração v5')
    ax.set_aspect('equal',adjustable='datalim');ax.grid(alpha=.25)
    fig.savefig(DOCS/'figures/trajectory-exploration-v5.png',dpi=180);plt.close(fig)
    body='''# Exploração, reset consistente e organização da supervisão da NARA

**Relatório técnico de desenvolvimento para PIBIC — versão 5**  
26 de setembro de 2026 · branch `AULO-LLM`

## Resumo

Esta atualização melhora a seleção e execução de metas da exploração, reorganiza
a interface em mapa, câmera e três abas e acrescenta um reset de simulação que
reposiciona a cadeira no corredor principal. O reset cancela a missão, preserva
arquivos históricos e reinicia a origem da odometria e o mapa SLAM sem destruir a
câmera RGB-D. A percepção VLM permanece assíncrona e não controla velocidades.
Os resultados são ensaios de desenvolvimento, acompanhados de testes automatizados;
não constituem avaliação com usuários, validação de segurança embarcada ou prova
de mapeamento completo. O sistema ainda pode pedir intervenção numa posição onde
não encontre movimento seguro.

**Palavras-chave:** IHC; NARA; RGB-D SLAM; Nav2; exploração; VLM; odometria; reset.

## Organização e histórico

Este capítulo descreve a implementação atual. Os relatórios v4 e v3 são anexados
como histórico e conservam arquitetura C4, grafo LangGraph, tópicos, contratos,
pesquisa de modelos, sonar e protocolo experimental. Para navegação, prevalecem
agora o Smac Hybrid-A* e a origem de odometria de sessão descritos neste capítulo.
As figuras e os ensaios dos anexos pertencem às versões antigas. A HMI definitiva
do GIPAR permanece separada da aplicação local; a integração visual com ela ainda
não foi realizada.
'''
    guide=(DOCS/'nara-reset-e-exploracao-v5.md').read_text()
    guide=guide[guide.index('## Operação'):]
    body+='\n'+guide
    body+=f'''\n## Resultados verificáveis

| Medição | Resultado observado | Limite de interpretação |
|---|---|---|
| Ensaio de exploração amostrado | {last['t']:.2f} s; {stats['distance_m']:.3f} m | Distância estimada por poses; não ground truth |
| Metas enviadas / alcançadas / falhas | {stats['goals_sent']} / {stats['goals_reached']} / {stats['failures']} | Uma meta estava em execução no fim da amostragem |
| Fotos / objetos propostos | {last['images']} / {last['objects']} | Contagem não mede acurácia dos rótulos |
| Reset pelo botão | HTTP {browser['accepted_http']}; {browser['reset_duration_ms']/1000:.2f} s | Duração de um ciclo; não tempo de frenagem física |
| Pose antes → depois do reset | ({browser['before']['x']:.3f}, {browser['before']['y']:.3f}) → ({browser['after']['x']:.3f}, {browser['after']['y']:.3f}) m | Origem da sessão sincronizada com reposicionamento |
| Pedido duplicado / movimento durante reset | HTTP {browser['duplicate_http']} / {browser['manual_http']} | Arbitragem impede comandos concorrentes |
| Estado após reset | stop_latched={browser['after']['stop_latched']}; missão ativa={browser['navigation']['active']} | Não reinicia exploração sem novo comando |
| Testes automatizados | 41 passaram | Incluem geração de sessão, stop, footprint e mudança de origem |
| Navegador | {len(browser['errors'])} erros JS; overflow desktop/celular {browser['desktop']['overflow']}/{browser['mobile']['overflow']} | Inspeção funcional; não estudo de usabilidade |

A amostragem de aproximadamente dois minutos registrou avanço contínuo no corredor.
A continuação posterior percorreu cerca de 53 m e alcançou 14 metas, mas terminou
pedindo intervenção após falhas numa sala. Esses dados constam na evidência da
primeira tentativa de reset, preservada como `reset-first-failed.json`; não se
omitiu a condição difícil e não se afirma cobertura total do campus. As duas
execuções não são um benchmark controlado de algoritmos.

A tentativa inicial sem avanço está preservada em
`exploration-bootstrap-failed.json`. O primeiro reset por remoção/recriação falhou
e motivou a arquitetura com odometria de sessão. O teste final usa o mesmo botão
e os endpoints reais, com a missão em execução antes do reset. Há JPEGs arquivados
nas sessões semânticas e snapshots de mapa/índice nas pastas de reset.
'''
    body+=figure('figures/trajectory-exploration-v5.png','Trajetória do ensaio amostrado: integração de poses durante exploração; não representa mapeamento completo.')
    body+=figure('evidence/reset-v5/interface-desktop.png','Interface reorganizada: mapa e câmera permanecem visíveis, com Conversar, Observações e Ajustes.')
    body+=figure('evidence/reset-v5/reset-complete.png','Estado após reset confirmado: cadeira no corredor, missão cancelada e mapa de sessão novo.')
    body+='''\n## Reproduzir e continuar a avaliação

`bash nara-sim/tools/start_research_stack.sh` inicia contêineres nomeados para
simulação, SLAM/Nav2 e aplicação web. Exige a imagem `nara-sim:jazzy` já construída,
ROS/Docker compatíveis e Ollama acessível na máquina. O script verifica a branch
e não troca de branch. Os comandos de log são `docker logs nara_research_sim`,
`docker logs nara_navigation_stack` e `docker logs nara_agent_app`. A interface
fica em `http://localhost:8000`. O launcher recompila o pacote antes de iniciar.

Código principal: `nara_simulation.py`, `nara_session_odometry.py`,
`nara_exploration.py`, `nara_navigation.py`, `nara_rgbd_mapping.py` e
`research_assets/mapping.js`. Configuração em `research_navigation.launch.py` e
`noblenara.launch.py`. Evidências em `docs/evidence/reset-v5/`. Os testes ficam em
`nara-sim/tests/`; a validação de navegador é `tools/verify_reset_ui.cjs`.

O próximo experimento deve comparar exploração geométrica, a mesma exploração
com memória visual e supervisão conversacional, e teleoperação. Use os mesmos
cenários e tarefas, repetições com poses iniciais controladas e separação entre
treino/ajuste e avaliação. Meça chegada, cobertura, colisões, tempo parado,
intervenções, latência por percentis, erros semânticos e compreensão das evidências.
O protocolo de IHC, incluindo NASA-TLX e análise qualitativa, permanece no anexo.
Ainda é necessário medir se a supervisão reduz carga ou melhora desempenho;
uma interface mais organizada por si só não demonstra esse efeito.

<div class="appendix"><h1>Anexos históricos · versões 4 e 3</h1>
<p>A especificação atual de reset, origem da odometria e planejador global é a
deste capítulo v5. Os documentos seguintes preservam as implementações e
pesquisas anteriores para rastreabilidade.</p></div>
'''
    (DOCS/'relatorio-nara-mapeamento-3d-v5.md').write_text(body)
    content=markdown.markdown(body,extensions=['tables','fenced_code'])
    previous=(DOCS/'relatorio-nara-mapeamento-3d-v4.html').read_text()
    css=re.search(r'<style>(.*?)</style>',previous,re.S).group(1)
    (DOCS/'relatorio-nara-mapeamento-3d-v5.html').write_text(f'<!doctype html><html lang="pt-BR"><head><meta charset="utf-8"><title>NARA · PIBIC v5</title><style>{css}</style></head><body>{content}</body></html>')
    print('Capítulo v5 e figura gerados das evidências.')


if __name__=='__main__':build()
