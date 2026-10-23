#!/usr/bin/env python3
"""Figuras vetoriais e gráfico da nuvem observada para o relatório PIBIC."""
import html
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'docs/figures'
OUT.mkdir(parents=True,exist_ok=True)

def diagram(filename, rows):
    width=760; height=80+len(rows)*170
    parts=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
           '<defs><marker id="arrow" markerWidth="10" markerHeight="10" refX="8" refY="3" orient="auto"><path d="M0,0 L0,6 L9,3 z" fill="#527180"/></marker></defs>',
           '<rect width="100%" height="100%" fill="white"/>']
    for i,(title,boxes,flow) in enumerate(rows):
        y=20+i*170
        parts.append(f'<rect x="10" y="{y}" width="740" height="134" rx="9" fill="#f3f7f8" stroke="#a8bec5"/>')
        parts.append(f'<text x="24" y="{y+24}" font-family="sans-serif" font-size="16" font-weight="bold" fill="#18323e">{html.escape(title)}</text>')
        n=len(boxes);bw=698/n-12
        for j,lines in enumerate(boxes):
            x=26+j*(bw+12); dashed=lines[0].startswith('*');lines=[l.lstrip('*') for l in lines]
            parts.append(f'<rect x="{x}" y="{y+40}" width="{bw}" height="78" rx="6" fill="white" stroke="#218594" '+('stroke-dasharray="5 4"' if dashed else '')+'/>')
            for k,line in enumerate(lines):
                parts.append(f'<text x="{x+9}" y="{y+60+k*19}" font-family="sans-serif" font-size="12" fill="#243a45">{html.escape(line)}</text>')
        if i<len(rows)-1:
            parts.append(f'<path d="M390,{y+134} L390,{y+169}" stroke="#527180" marker-end="url(#arrow)"/>')
            parts.append(f'<text x="405" y="{y+155}" font-family="sans-serif" font-size="11" fill="#395463">{html.escape(flow)}</text>')
    parts.append('</svg>');(OUT/filename).write_text(''.join(parts))

diagram('architecture.svg',[
 ('1 · Navegador / IHC (protótipo local)',[['Chat e comandos','texto / parada direta'],['Mapa Three.js','pontos + marcos'],['Revisão humana','corrigir / confirmar / rejeitar']], 'HTTP JSON, PLY e WebSocket de telemetria'),
 ('2 · FastAPI / cognição e memória', [['API e trabalhos','fila VLM de tamanho 1'],['LangGraph + LLM','intenção / IDs observados'],['RGBDMap + Ollama','voxels / propostas visuais']], 'rclpy: RGB-D + TF; execução separada da inferência'),
 ('3 · ROS 2 Jazzy / componentes robóticos', [['NaraRosNode','LiDAR + watchdog 30 Hz','Twist com trava'],['MappingService','RGB + depth + K','TF no timestamp'],['*SLAM / Nav2 (próximo)','OccupancyGrid / costmaps','NavigateToPose + monitor']], 'ros_gz_bridge: mensagens ROS ↔ Gazebo'),
 ('4 · Gazebo Sim 8 Harmonic', [['Sensores virtuais','RGB-D 640 × 480','LiDAR 720 feixes'],['NARA incorporada','DiffDrive + colisões','visual CAD preservado'],['Campus de pesquisa','36 × 28 m / 6 salas','60 modelos estáticos']], '')])
diagram('state-graph.svg',[
 ('Grafo ativo: processamento de um comando', [['Entrada','user_input + motion_epoch'],['parse_intent','LLM → RobotAction'],['Roteamento','ação permitida']], 'arestas condicionais de ação'),
 ('Rotas de observação e consulta', [['observe_map','VLM assíncrono','RGB-D → proposta'],['query_map','somente IDs confirmados','posição recuperada'],['describe_scene / chat','resposta ao operador','sem rota autônoma']], 'generate_response → END'),
 ('Rotas de movimento do protótipo', [['safety_guard','epoch + trava + LiDAR'],['motion_executor','velocidade limitada','invalidação por parada'],['autonomous_explorer','heurística local LiDAR','não é frontier SLAM']], 'parada lateral, independente do grafo'),
 ('Supervisor espacial de referência (separado)', [['IntentParser → Guard','rótulos do vocabulário'],['GoalPlanner → Gate','Dijkstra + aprovação'],['Dispatch → Monitor','Nav2 / cancel_goal_async','configuração ainda exigida']], '')])

manifest=json.loads((ROOT/'nara-sim/src/smartwheelchair/worlds/nara_research.json').read_text())
fig,ax=plt.subplots(figsize=(10,8));ax.set_facecolor('#f3f5f6')
for obj in manifest['objects']:
    if obj['id']=='floor':continue
    x,y,z=obj['position'];sx,sy,sz=obj['size'];color=list(map(float,obj.get('color','.20 .4 .6 1').split()))[:3]
    patch=Rectangle((x-sx/2,y-sy/2),sx,sy,facecolor=color,edgecolor='#46515e',lw=.4) if obj['geometry'] in ('box','compound') else Circle((x,y),sx,facecolor=color,edgecolor='#46515e',lw=.4)
    ax.add_patch(patch)
for room in manifest['rooms']:
    ax.text(*room['center'],room['name'],ha='center',va='center',bbox=dict(facecolor='white',alpha=.9,edgecolor='none'),fontsize=10)
ax.scatter([0],[0],s=65,c='#00889a');ax.text(.6,.6,'NARA / início',color='#006675')
ax.annotate('Porta estreita: 0,70 m',(24,-2),(22,-.4),fontsize=8,arrowprops={'arrowstyle':'->'})
ax.annotate('Obstáculo pequeno',(4,4),(1,3),fontsize=8,arrowprops={'arrowstyle':'->'})
ax.set(xlim=(-7,31),ylim=(-15,15),xlabel='X (m)',ylabel='Y (m)',title='Campus NARA: 36 × 28 m / verdade de referência')
ax.set_aspect('equal');ax.grid(alpha=.12);fig.tight_layout();fig.savefig(OUT/'campus-plan.png',dpi=170);plt.close(fig)

ply=ROOT/'docs/evidence/observed-map.ply'
if ply.exists():
    lines=ply.read_text().split('end_header\n',1)[1].strip().splitlines()
    data=np.array([list(map(float,line.split())) for line in lines])
    if len(data):
        fig=plt.figure(figsize=(9,6));ax=fig.add_subplot(projection='3d')
        sample=data[::max(1,len(data)//8000)]
        ax.scatter(sample[:,0],sample[:,1],sample[:,2],c=sample[:,3:6]/255,s=2,depthshade=False)
        ax.set(xlabel='X (m)',ylabel='Y (m)',zlabel='Z (m)',title='Nuvem RGB-D observada / frame odom')
        ax.set_box_aspect(np.maximum(np.ptp(sample[:,:3],axis=0),.1));ax.view_init(25,-125)
        fig.tight_layout();fig.savefig(OUT/'observed-cloud.png',dpi=170);plt.close(fig)
