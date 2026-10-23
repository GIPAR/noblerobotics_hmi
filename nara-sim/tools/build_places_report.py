"""Relatório v6 a partir de evidências; não altera a missão ou o simulador."""
import html,json,re
from pathlib import Path
import markdown
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch

ROOT=Path(__file__).resolve().parents[2];DOCS=ROOT/'docs';E=DOCS/'evidence/semantic-v6'

def figure(src,caption):return f'<figure><img src="{src}" alt="{html.escape(caption)}"><figcaption>{html.escape(caption)}</figcaption></figure>'

def build():
    trial=json.loads((E/'stable-trial.json').read_text());end=trial[-1]['exploration']
    before=json.loads((E/'stable-mapping.json').read_text());after=json.loads((E/'restored-mapping.json').read_text())
    browser=json.loads((E/'browser.json').read_text());tests=(E/'tests.txt').read_text()
    count=int(re.search(r'Ran (\d+) tests',tests).group(1))
    if not tests.rstrip().endswith('OK'):raise RuntimeError('Testes ainda não passaram')
    if browser['errors'] or not browser['hover_description']:raise RuntimeError('Verificação da interface incompleta')
    figs=DOCS/'figures';figs.mkdir(exist_ok=True)
    fig,ax=plt.subplots(figsize=(7.4,3.7),constrained_layout=True)
    ax.plot([r['pose'][0] for r in trial],[r['pose'][1] for r in trial],'-o',markersize=2,color='#087c8c')
    ax.set(xlabel='X na odometria de sessão (m)',ylabel='Y (m)',title='Ensaio estável: avanço no corredor, amostrado a cada 5 s')
    ax.grid(alpha=.2);fig.savefig(figs/'places-trajectory-v6.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,5.7));ax.set_xlim(0,10);ax.set_ylim(0,6);ax.axis('off')
    def box(x,y,w,h,title,detail,color):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.10',facecolor=color,edgecolor='#334155'))
        ax.text(x+w/2,y+h-.26,title,ha='center',va='top',fontsize=11,fontweight='bold',color='#0f172a')
        ax.text(x+w/2,max(y+.18,y+h-.65),detail,ha='center',va='top',fontsize=9,linespacing=1.5,color='#0f172a')
    def arrow(a,b):ax.add_patch(FancyArrowPatch(a,b,arrowstyle='->',mutation_scale=14,linewidth=1.3,color='#334155'))
    box(.2,4.75,9.5,.85,'Navegador / IHC','Mapa 3D, evidências, chat, parada e salvar · HTTP / WebSocket','#ecfeff')
    box(.2,2.85,4.5,1.45,'Backend / LangGraph','Intenção → ferramentas → consulta / proposta\nSíntese de lugares e ranking de IDs seguros','#cffafe')
    box(5.2,2.85,4.5,1.45,'Percepção e memória','RGB-D + TF da captura → VLM → objetos\nVistas independentes → lugar → JSON / JPEG','#fef3c7')
    box(.2,1.05,4.5,1.35,'ROS 2 / Nav2 / gateway','Meta assíncrona · costmap e footprint\nLiDAR + depth veto · stop/epoch · Twist','#dcfce7')
    box(5.2,1.05,4.5,1.35,'RTAB-Map / geometria','RGB-D + odom + scan → mapa / nuvem\nTF map→odom · banco persistente','#e0e7ff')
    box(.2,.05,9.5,.65,'Gazebo Harmonic / NARA','Física, câmera RGB-D, LiDAR dianteiro/traseiro, odometria de rodas','#f1f5f9')
    for a,b in [((2.45,4.75),(2.45,4.3)),((7.45,4.75),(7.45,4.3)),((2.45,2.85),(2.45,2.4)),((7.45,2.85),(7.45,2.4)),((2.45,1.05),(2.45,.7)),((7.45,1.05),(7.45,.7)),((5.2,3.55),(4.7,3.55)),((5.2,1.7),(4.7,1.7))]:arrow(a,b)
    fig.tight_layout();fig.savefig(figs/'places-architecture-v6.png',dpi=180);plt.close(fig)
    body=(DOCS/'nara-lugares-e-recuperacao-v6.md').read_text()
    table=f'''\n| Verificação | Resultado registrado | Limite |\n|---|---|---|\n| Ensaio no corredor | {trial[-1]['elapsed']} s; {end['distance_m']:.3f} m | Poses de odometria, não deslocamento de ground truth |\n| Metas enviadas / alcançadas / falhas | {end['goals_sent']} / {end['goals_reached']} / {end['failures']} | Uma meta continuava ativa ao fim; depois foi pausada |\n| Imagens / objetos localizados | {before['semantic_memory']['keyframe_count']} / {len(before['objects'])} | Propostas, sem medir precisão semântica |\n| Regiões de evidência | {len(before['semantic_memory']['regions'])} | Não significa o mesmo número de salas reais |\n| Restauração do backend | {after['semantic_memory']['keyframe_count']} fotos; mesmos IDs de objetos | Destinos antigos aguardam relocalização |\n| Testes | {count} passaram | Geometria, abstenção, persistência, TF, parada e gerações |\n| Navegador desktop/celular | sem overflow; {len(browser['errors'])} erros JS | Ensaio funcional, não estudo IHC |\n| Teclado e descrição | câmera move; chat não desloca; hover funciona | Nenhum POST de movimento durante as teclas |\n| Caso do pedestal | sem saída sustentada | Inclinação física e retornos próximos exigem investigação |\n'''
    body=body.replace('## 4. Percepção',figure('figures/places-architecture-v6.png','Componentes atuais e fronteiras: a percepção e a política motora operam independentemente da inferência conversacional.')+'\n\n## 4. Percepção')
    body=body.replace('## 9. Protocolo',table+figure('figures/places-trajectory-v6.png','Trajetória amostrada no corredor; não evidencia cobertura de todas as salas.')+figure('evidence/semantic-v6/interface-desktop.png','Interface preservada com linha, esfera elevada, nome e descrição do lugar. Nome incerto é exibido como hipótese.')+figure('evidence/semantic-v6/stuck-gazebo.png','Imagem fornecida pelo usuário: caso preservado em que a recuperação não demonstrou saída sustentada.')+'\n\n## 9. Protocolo')
    body+='\n<div class="appendix"><h1>Anexos históricos · versões 5, 4 e 3</h1><p>Os ensaios e o código dos anexos pertencem às versões antigas. Para memória, persistência e recuperação, prevalece a descrição v6.</p></div>\n'
    (DOCS/'relatorio-nara-mapeamento-3d-v6.md').write_text(body)
    content=markdown.markdown(body,extensions=['tables','fenced_code'])
    previous=(DOCS/'relatorio-nara-mapeamento-3d-v5.html').read_text();css=re.search(r'<style>(.*?)</style>',previous,re.S).group(1)
    css+='\nfigure img{max-height:115mm;object-fit:contain} table{font-size:9pt} a{overflow-wrap:anywhere}'
    (DOCS/'relatorio-nara-mapeamento-3d-v6.html').write_text(f'<!doctype html><html lang="pt-BR"><head><meta charset="utf-8"><title>NARA · PIBIC v6</title><style>{css}</style></head><body>{content}</body></html>')
    print('Capítulo, resultados e figuras v6 gerados das evidências.')

if __name__=='__main__':build()
