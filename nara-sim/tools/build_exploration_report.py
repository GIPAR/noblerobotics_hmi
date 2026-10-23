"""Relatório v4 reproduzível a partir das evidências, sem comandar o robô."""
from pathlib import Path
import html
import json
import re

import markdown
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[2]
DOCS = REPO / 'docs'
EVIDENCE = DOCS / 'evidence/exploration-v4'
SCRIPTS = REPO / 'nara-sim/src/smartwheelchair/scripts'


def read(name):
    return json.loads((EVIDENCE / name).read_text())


def figure(filename, caption):
    return ('<figure><img src="' + filename + '" alt="' + html.escape(caption) +
            '"><figcaption>' + html.escape(caption) + '</figcaption></figure>')


def diagrams():
    (DOCS / 'figures').mkdir(exist_ok=True)
    rows = [
        ('Mapa vivo', 'RTAB-Map · RGB-D, rodas e LiDAR', 'Grade observada / TF / nuvem 3D'),
        ('Exploração contínua', 'Fronteiras · conectividade · footprint', 'Novidade / falhas / progresso / recuperação'),
        ('Execução independente do VLM', 'Nav2 → Collision Monitor → gateway', 'Uma saída Twist; sensores recentes; stop epoch'),
        ('Memória visual em paralelo', 'Keyframe com pose → worker VLM', 'JPEG / objetos RGB-D / hipóteses multivista'),
        ('IHC e supervisor', 'Chat / marcos / fotos / parada', 'LLM seleciona habilidade ou ID; revisão humana'),
    ]
    pieces = ['<svg xmlns="http://www.w3.org/2000/svg" width="860" height="560" viewBox="0 0 860 560"><rect width="860" height="560" fill="white"/>']
    for i, (title, detail, evidence) in enumerate(rows):
        y = 8 + i * 110
        pieces.append(f'<rect x="8" y="{y}" width="844" height="91" rx="7" fill="#edf5f7" stroke="#318594"/>')
        for n, line in enumerate((title, detail, evidence)):
            pieces.append(f'<text x="26" y="{y + 27 + n * 25}" font-family="Arial" font-size="{17 if n == 0 else 14}" fill="#193f4e">{html.escape(line)}</text>')
        if i < 4:
            pieces.append(f'<path d="M430,{y+92} v13 m-5,-5 l5,5 l5,-5" fill="none" stroke="#176877" stroke-width="2"/>')
    pieces.append('</svg>')
    (DOCS / 'figures/exploration-v4.svg').write_text(''.join(pieces))

    initial = read('first-integration.json')
    final = read('integration-final.json')
    fig, ax = plt.subplots(figsize=(7.6, 5.1), constrained_layout=True)
    ax.plot([p['x'] for p in initial], [p['y'] for p in initial], '-o',
            markersize=2.4, color='#007f93', label='Ensaio inicial: ~100 s')
    ax.plot([p['pose']['x'] for p in final], [p['pose']['y'] for p in final], '-o',
            markersize=2.4, color='#ab5b16', label='Ensaio final: ~150 s')
    for sample, color in ((initial[0], '#007f93'), (final[0]['pose'], '#ab5b16')):
        ax.scatter(sample['x'], sample['y'], marker='s', s=50, color=color, zorder=4)
    ax.set(xlabel='X na odometria (m)', ylabel='Y na odometria (m)',
           title='Trajetórias observadas em dois ensaios de desenvolvimento')
    ax.set_aspect('equal', adjustable='datalim')
    ax.grid(alpha=.25)
    ax.legend(loc='best', fontsize=9)
    fig.savefig(DOCS / 'figures/trajectory-exploration-v4.png', dpi=180)
    plt.close(fig)


def excerpt(filename, start, end):
    source = (SCRIPTS / filename).read_text()
    a = source.index(start)
    return source[a:source.index(end, a)].rstrip()


def build():
    diagrams()
    state = read('state-final.json')
    mapping = read('mapping-final.json')
    browser = read('browser.json')
    stop = read('stop-final.json')
    nav = read('navigation-after-stop.json')
    stats = state['exploration']
    memory = mapping['semantic_memory']
    manual = read('manual-exclusion-final.json')
    intro = '''# Exploração contínua, percepção assíncrona e memória multivista da NARA

**Relatório técnico de desenvolvimento e proposta experimental para PIBIC**  
Versão 4 · 26 de setembro de 2026 · Branch `AULO-LLM`

## Resumo

Esta atualização corrige o término prematuro da exploração da cadeira NARA e
integra navegação contínua por metas sobre um mapa SLAM vivo, percepção visual em
worker separado, registro das poses de captura, persistência de evidências e
hipóteses de ambiente baseadas em vistas distintas. O controle métrico permanece
no Nav2 e nos filtros geométricos de segurança; o LLM escolhe habilidades e marcos,
e o VLM propõe rótulos ancorados em imagens reais. Os ensaios documentam deslocamento,
falhas e recuperação, inclusive um erro de serialização ROS corrigido. Não se
apresenta uma taxa de sucesso científica, classificação completa de cômodos ou
garantia de segurança embarcada. O valor para IHC depende de medir se a memória
visual e a supervisão melhoram tarefas e compreensão do usuário.

**Palavras-chave:** IHC; exploração por fronteiras; RGB-D SLAM; VLM; Nav2;
LangGraph; evidência visual; supervisão humana.

## Organização e histórico

O capítulo inicial deste PDF descreve a implementação atual v4. O relatório v3
está anexado integralmente, identificado como **histórico**, para conservar a
arquitetura C4, tópicos ROS, contratos de comando, pesquisa de modelos, pesquisa
de sonar e protocolo experimental. As pendências antigas de exploração Nav2 por
fronteiras e persistência de capturas foram parcialmente resolvidas nesta versão.
A memória atual ainda não é um grafo completo de relações 3D nem segmentação de
salas. O anexo não deve ser interpretado como a especificação atual desses pontos.

O código e as evidências são locais; não houve commit, push ou alteração da HMI
definitiva do GIPAR. A aplicação pode ser consultada em `http://localhost:8000`.
'''
    guide = (DOCS / 'nara-exploracao-continua-e-memoria.md').read_text()
    guide = guide[guide.index('## Como usar'):]
    guide = re.sub(r'```mermaid[\s\S]*?```', figure('figures/exploration-v4.svg',
                   'Fluxo atual. A percepção roda em paralelo ao percurso; as setas representam dependências funcionais, não uma sequência bloqueante.'), guide)
    guide = guide[:guide.index('O [relatório completo v4]')]
    rows = f'''## Resultados observados e sua interpretação

| Medição | Ensaio final | Interpretação |
|---|---|---|
| Duração amostrada | 146,90 s, seguida de parada e leitura final | Aproximadamente 150 s; teste deliberadamente limitado |
| Distância acumulada pelo monitor | {stats['distance_m']:.3f} m | Estimativa por poses; não distância de ground truth |
| Metas enviadas / alcançadas / falhas | {stats['goals_sent']} / {stats['goals_reached']} / {stats['failures']} | Uma meta estava em execução na parada |
| Recuperações com deslocamento | {stats['recoveries']} | Ré limitada e guard ativo; não garante escapar de qualquer posição |
| Fotos salvas / objetos propostos localizados | {memory['keyframe_count']} / {len(mapping['objects'])} | Localização por profundidade não prova que o rótulo está correto |
| Regiões / hipóteses com consenso multivista | {len(memory['regions'])} / {sum(r['status']=='multi_view_hypothesis' for r in memory['regions'])} | Evidência insuficiente preservada; não se inventaram salas confirmadas |
| Comando manual concorrente | HTTP {manual['http']} | Arbitragem mantém uma missão de movimento |
| Resposta HTTP a “pare” | {stop['latency_ms']:.2f} ms | Uma amostra; não mede frenagem física |
| Estado final da missão | {nav['status']}; ativa: {nav['active']} | Cancelamento concluído; stop_latched: {state['stop_latched']} |
| Testes automatizados | 33 passaram | Fixtures e integração de serialização no ambiente ROS |
| Desktop / celular | {len(browser['errors'])} erros JS; overflow {browser['desktop']['overflow']} / {browser['mobile']['overflow']} | Foto real carregada; não é estudo de usabilidade |

O primeiro ensaio, anterior ao contrato visual obrigatório e à recuperação atual,
foi de aproximadamente 100 s: 13,537 m, três metas alcançadas, 15 fotos e 21 propostas
localizadas. Um segundo ensaio em posição apertada teve pouco deslocamento e
motivou a recuperação. Não se compararam aleatoriamente algoritmos nem modelos;
esses números descrevem versões e condições distintas. Os registros negativos
permanecem na pasta de evidências para rastreabilidade.
'''
    rows += figure('figures/trajectory-exploration-v4.png',
                    'Trajetórias amostradas pela API em odometria. Quadrados marcam o início de cada ensaio; não se trata de uma curva de ground truth nem de execução única.')
    rows += figure('evidence/exploration-v4/classroom-observation.jpg',
                    'Imagem real da câmera simulada no primeiro ensaio. A câmera observa mesas e cadeiras através de uma abertura; a pose do robô não prova que ele está dentro da sala.')
    rows += figure('evidence/exploration-v4/interface-desktop.png',
                    'Interface durante o ensaio final: mapa observado, progresso da exploração e controles. Foram preservados cores e componentes da interface local.')
    rows += figure('evidence/exploration-v4/semantic-memory.png',
                    'Histórico com foto, objetos propostos, vistas distintas e aviso de evidência insuficiente. Um frame pouco informativo pode não sustentar identificação do cômodo.')
    implementation = '''## Contratos, fronteiras e código verificável

O StateGraph interpreta a solicitação e inicia `ExplorationService`; a resposta
rápida confirma **início**, e a missão continua em uma thread independente.
`END` nessa chamada não significa que o robô terminou de explorar. O monitor
consulta a Action assíncrona do Nav2 e pode trocar metas. A parada não depende
de invocar o grafo ou terminar a inferência. O código evita `join` bloqueante em
callbacks, mas Python/rclpy e o simulador não oferecem uma certificação hard real-time.

| Interface | Contrato e responsabilidade |
|---|---|
| `POST /api/explore/start` | Início explícito, idempotente; exige SLAM/TF/Nav2 e sensores recentes |
| `GET /api/explore/state` | active, status, detail, goal, distance_m, goals_sent/reached, failures, recoveries, keyframes_requested |
| `POST /api/chat` | JSON da intenção; “pare” usa caminho direto, sem aguardar o LLM |
| `GET /api/mapping` | Geometria observada, objetos, keyframes, regiões e evidência |
| `GET /api/mapping/keyframes/{id}/image` | Foto arquivada de uma captura existente |
| `GET /api/mapping/graph.json` | Exportação do mapa e memória da sessão |
| ROS Action `NavigateToPose` | Pose em `noblenara/alfa/map`; feedback, resultado e cancelamento |
| `/noblenara/alfa/scan` e `/noblenara/alfa/scan_rear` | LaserScan para costmaps/guard; rear é cobertura auxiliar acrescentada na simulação |
| `/noblenara/alfa/cmd_vel` | Twist emitido pelo gateway único; modelo não publica velocidades |

Os paths ROS completos restantes, incluindo RGB/depth/CameraInfo, estão no anexo.
Os contadores são da instância do serviço; reinício de exploração não promete uma
nova sessão científica com todas as medidas zeradas. O registro usado em cada
ensaio explicita o estado inicial.

### Início com epoch e uma única thread

```python
__START__
```

### Registro, votação e limites

`SemanticMemory.add` recebe a pose de captura, a descrição validada, as propostas,
objetos localizados e a imagem. Só associa regiões próximas se `clear_segment`
autorizar o segmento observado entre as poses. A persistência grava JPEG e JSON
atomicamente para o índice; o sistema não reinterpreta um arquivo antigo como
memória válida após reset da odometria. Cada objeto mantém status de proposta
visual ou revisão humana, e acessibilidade continua desconhecida sem medição.

### Parada e cancelamento

```python
__STOP__
```

### Recuperação geométrica

```python
__RECOVERY__
```

`publish_twist` converte linear/angular para `float`, impõe limites e aplica o
guard a cada comando. A recuperação não depende de uma saída generativa do VLM.
Os processos ROS, navegação e inferência são executados separadamente; uma pausa
do VLM não é usada como condição para rodar a malha reativa.

## Método experimental proposto para esta evolução

Hipótese H1: evidência visual com pose e incerteza melhora o acerto de escolha de
destinos e a compreensão do estado, comparada com a mesma interface sem semântica.
Hipótese H2: keyframes assíncronos reduzem tempo parado por inferência, comparados
com um pipeline sequencial, mantendo iguais o mapa, sensores, Nav2 e limites.
Hipótese H3: uma política semântica de seleção de fronteiras reduz deslocamento
para encontrar um alvo, comparada com o seletor geométrico atual. H3 exige implementar
a política e testá-la; não foi demonstrada por esta versão.

Use cenas e objetivos fixos, múltiplas sementes de início/obstáculos, a mesma
cadeira/footprint e perfis de acessibilidade medidos. Compare teleoperação,
exploração geométrica, memória semântica com supervisão e, posteriormente,
exploração orientada por valor semântico. Registre resultados de cada tentativa,
falhas, intervenções, tempo/distância, cobertura de área navegável e revisitas.
Para semântica, anote ground truth e calcule precisão/recall de rótulos, erro
métrico de objetos e acerto/abstenção de classes de ambiente. Fotos/objetos
propostos não são suficientes para afirmar acurácia.

Colete latências p50/p95 separadamente para API, inferência, idade da imagem, meta
Nav2 e cancelamento. Meça tempo de inferência com navegação concorrente; benchmark
isolado não representa a carga conjunta. Em IHC, tarefas contrabalanceadas,
NASA-TLX, compreensão do modo ativo, confiança calibrada e entrevistas temáticas
ajudam a separar benefício da interface do benefício do LLM. Reporte intervalos
de confiança e justifique número de tentativas/participantes. O protocolo não
foi executado como estudo com usuários nesta etapa.

## Limitações e próximos resultados necessários

O VLM continua confundindo algumas superfícies com objetos; votos concordantes
podem compartilhar o mesmo erro. Uma observação por RGB-D não é segmentação ou
malha completa do museu. As poses semânticas permanecem em odometria e ainda não
estão ancoradas a keyframes corrigidos pelo grafo de poses do RTAB-Map. Associações
por segmento livre são mais conservadoras que distância pura, mas não constituem
uma segmentação de salas ou análise de portas. A próxima integração deve usar
topologia de salas/portas e otimização de poses.

A navegação ainda teve falhas em passagens apertadas; após quatro metas consecutivas
sem sucesso, o comportamento implementado é bloquear e solicitar intervenção.
Não se avaliou sonar, ESP32-CAM, protótipo físico nem múltiplas cadeiras nesta
atualização. Preservar sensores métricos e uma parada independente é necessário
para comparar modelos sem alterar o risco experimental. A HMI definitiva não foi
modificada; os endpoints e a extensão local servem de base para integração posterior.

## Reprodução e artefatos

Código: `nara-sim/src/smartwheelchair/scripts/nara_exploration.py`,
`nara_semantic_memory.py`, `nara_rgbd_mapping.py`, `nara_agent_node.py`,
`nara_navigation.py`, `nara_web_server.py` e `research_assets/mapping.js`.
Configuração: `launch/research_navigation.launch.py`. Testes em `nara-sim/tests/`.
Resultados: `docs/evidence/exploration-v4/`; capturas originais em
`nara-sim/evidence/semantic/<sessão>/observations.json` e JPEGs adjacentes.

O capítulo atual é gerado por `tools/build_exploration_report.py` e
`tools/render_exploration_report.cjs`, usando evidências salvas, sem iniciar missões.
O renderer combina o capítulo atual com o PDF v3 preservado, via `pdfunite`.

## Referências complementares

1. YOKOYAMA, N. et al. VLFM: Vision-Language Frontier Maps for Zero-Shot Semantic
   Navigation. [Artigo dos autores](https://arxiv.org/abs/2312.03275).
   O seletor atual não implementa o mapa de valores do VLFM.
2. LABBÉ, M.; MICHAUD, F. [RTAB-Map](https://introlab.github.io/rtabmap/).
3. NAV2. [Collision Monitor, documentação Jazzy](https://docs.nav2.org/jazzy/configuration_and_development/configuration_guide/core_servers/collision_monitor/).
4. QWEN TEAM. [Qwen3.5-2B, modelo usado](https://huggingface.co/Qwen/Qwen3.5-2B).
5. NAV2. [Navigating while Mapping, documentação Jazzy](https://docs.nav2.org/jazzy/tutorials/general_tutorials/navigation2_with_slam/navigation2_with_slam/).

As demais referências primárias sobre IHC, LangGraph, scene graphs e sonar constam
no anexo histórico. Os resultados desses trabalhos não foram atribuídos à NARA.

<div class="appendix"><h1>Anexo histórico · arquitetura e pesquisa v3</h1>
<p>O documento a seguir registra a implementação anterior. Para exploração,
persistência visual, regiões de observação e ensaios atuais, prevalece o capítulo v4
que antecede este anexo.</p></div>
'''
    implementation = implementation.replace('__START__', excerpt('nara_exploration.py', '    def start(', '    def stop('))
    implementation = implementation.replace('__STOP__', excerpt('nara_agent_node.py', '    def stop_robot(', '    def resume_robot('))
    implementation = implementation.replace('__RECOVERY__', (SCRIPTS / 'nara_exploration.py').read_text().split('    def _backoff(', 1)[1])
    # Preserve the method declaration in the reference excerpt.
    implementation = implementation.replace('```python\nself,epoch,event):', '```python\n    def _backoff(self,epoch,event):')
    body = intro + '\n' + guide + '\n' + rows + '\n' + implementation
    (DOCS / 'relatorio-nara-mapeamento-3d-v4.md').write_text(body)
    content = markdown.markdown(body, extensions=['tables', 'fenced_code'])
    css = '''@page{size:A4;margin:18mm 17mm 20mm}*{box-sizing:border-box}body{font:11pt/1.42 Arial,Helvetica,sans-serif;color:#23343e;margin:0}h1{font-size:22pt;line-height:1.18;color:#173e4c;margin:0 0 16pt}h2{font-size:15pt;color:#174f61;margin:20pt 0 8pt;break-after:avoid}h3{font-size:12pt;color:#174f61;break-after:avoid}p{margin:7pt 0;orphans:3;widows:3}a{color:#166378}table{border-collapse:collapse;width:100%;font-size:9pt;line-height:1.35;margin:11pt 0;table-layout:fixed}th,td{border:1px solid #bdcdd2;text-align:left;padding:6pt;overflow-wrap:anywhere}th{background:#e9f2f5}thead{display:table-header-group}tr{break-inside:avoid}code{font:8.5pt/1.3 'DejaVu Sans Mono',monospace;overflow-wrap:anywhere}pre{background:#f1f5f7;border:1px solid #d5e0e5;padding:8pt;white-space:pre-wrap;overflow-wrap:anywhere;margin:10pt 0}figure{margin:13pt 0;break-inside:avoid}figure img{display:block;max-width:100%;max-height:150mm;margin:auto}figcaption{font-size:9pt;line-height:1.35;color:#516771;margin-top:6pt}ul,ol{padding-left:18pt}li{margin:5pt 0}.appendix{break-before:page}'''
    page = f'<!doctype html><html lang="pt-BR"><head><meta charset="utf-8"><title>NARA · Relatório PIBIC v4</title><style>{css}</style></head><body>{content}</body></html>'
    (DOCS / 'relatorio-nara-mapeamento-3d-v4.html').write_text(page)
    print('Relatório v4: capítulo atual, Markdown, HTML e figuras gerados.')


if __name__ == '__main__':
    build()
