#!/usr/bin/env python3
"""Atualiza o artigo técnico mantendo a primeira evidência e acrescentando Nav2."""
from pathlib import Path
import json
import re
ROOT=Path(__file__).resolve().parents[2];DOCS=ROOT/'docs'
nav=json.loads((DOCS/'evidence/navigation/integration.json').read_text())
browser=json.loads((DOCS/'evidence/navigation/browser.json').read_text())
base=(DOCS/'relatorio-nara-mapeamento-3d.rendered.html').read_text()
base=base.replace('Mapeamento RGB-D em 3D e supervisão semântica para a cadeira de rodas NARA','Mapeamento 3D, SLAM e navegação supervisionada da cadeira NARA')
base=base.replace('Data: 26 de setembro de 2026','Versão 2 · 26 de setembro de 2026')
base=base.replace('Ensaios de integração verificaram movimento curto, bloqueio por parada, exportação geométrica e funcionamento da interface.', 'Ensaios de integração verificaram movimento curto, bloqueio por parada, exportação geométrica e funcionamento da interface. Na segunda etapa, foram ativados SLAM Toolbox e Nav2, com navegação por destino métrico, cancelamento assíncrono e um único gateway previsto para a velocidade final.')
base=base.replace('parada travada e descarte de comandos antigos.</td>', 'parada travada e descarte de comandos antigos; SLAM 2D e navegação Nav2 por pose métrica.</td>')
base=base.replace('Nav2 e seus lifecycle services não são inicializados automaticamente pelo launch de simulação atual [11].', 'O launch de simulação inicia a física e as pontes; a pilha SLAM/Nav2 é iniciada separadamente por research_navigation.launch.py [11].')
base=base.replace('floor(p_fixed_xyz / 0.10 m)','floor(p_fixed_xyz / 0.07 m)')
base=base.replace('Mantém até 60 mil voxels', 'A versão 2 mantém até 100 mil voxels')
base=base.replace('Ainda é preciso configurar Nav2/Collision Monitor para publicar em <code>cmd_vel/safe</code>, mantendo o gateway como único publisher final.', 'Essa configuração foi implementada na versão 2 em um gateway integrado separado da referência: Nav2 → cmd_vel/raw → Collision Monitor → cmd_vel/safe → trava → cmd_vel final.')
base=base.replace('12. Evidências e resultados de integração','12. Evidências da primeira etapa RGB-D')
base=base.replace('15. Próximos passos e reprodução','15. Evolução semântica e reprodução')
base=base.replace('e integrar Nav2 com arbitragem de velocidade e parada independente.', 'e vincular essas metas à integração Nav2 da versão 2; a arbitragem de velocidades já está ativa, mas a parada física continua futura.')
base=base.replace('./nara-sim/run_sim.sh agent alfa  # outro terminal','./nara-sim/run_sim.sh agent alfa  # outro terminal\n./nara-sim/run_sim.sh autonomy alfa  # SLAM + Nav2, terceiro terminal')
base=base.replace('figures/architecture.svg','figures/architecture-navigation.svg')
base=base.replace('Interface experimental: localhost:8000', 'Interface experimental: localhost:8000')
base=base.replace('Antes de submissão científica, revise', 'O ensaio adicional de navegação da versão 2 aparece a seguir. Antes de submissão científica, revise')

# Figura nativa; componentes em quatro camadas, com canais explicitados.
svg='''<svg xmlns="http://www.w3.org/2000/svg" width="760" height="680" viewBox="0 0 760 680">
<defs><marker id="a" markerWidth="8" markerHeight="8" refX="7" refY="3" orient="auto"><path d="M0,0 L0,6 L7,3z" fill="#176877"/></marker></defs>
<rect width="760" height="680" fill="white"/>
'''
rows=[('1 · Front-end IHC / navegador',['Chat e revisão de marcos','Nuvem 3D + grade SLAM','Destino, rota e parada'],'HTTP JSON / WebSocket / PLY / PNG / NPZ'),
      ('2 · Backend FastAPI / LangGraph',['LLM: intenção e consulta por IDs','RGB-D + VLM em workers','NavigationService: ação e cancelamento'],'ROS Actions + tópicos; parada sem inferência'),
      ('3 · Middleware ROS 2 Jazzy',['SLAM Toolbox: map + TF','Nav2: Navfn / DWB / costmaps','Collision Monitor + gateway'],'cmd_vel/raw → cmd_vel/safe → trava → cmd_vel final'),
      ('4 · Gazebo Harmonic / ros_gz_bridge',['NARA: DiffDrive e odometria','LiDAR + RGB-D + calibração','Campus: colisões e móveis compostos'],'Sensores → SLAM, Nav2 e reconstrução; /clock comum')]
for i,(title,boxes,flow) in enumerate(rows):
 y=15+i*163
 svg+=f'<rect x="10" y="{y}" width="740" height="127" rx="8" fill="#f0f5f6" stroke="#a8bec5"/><text x="24" y="{y+24}" font-family="Arial" font-size="16" font-weight="bold" fill="#153641">{title}</text>'
 for j,box in enumerate(boxes):
  x=24+j*238
  svg+=f'<rect x="{x}" y="{y+42}" width="225" height="56" rx="5" fill="white" stroke="#218594"/><text x="{x+8}" y="{y+75}" font-family="Arial" font-size="11" fill="#20323c">{box}</text>'
 svg+=f'<text x="24" y="{y+116}" font-family="Arial" font-size="11" fill="#526971">{flow}</text>'
 if i<3:svg+=f'<path d="M380,{y+128} L380,{y+158}" stroke="#176877" marker-end="url(#a)"/>'
svg+='</svg>'; (DOCS/'figures/architecture-navigation.svg').write_text(svg)

append=f'''
<div class="page"></div><h2>17. Atualização: odometria, SLAM e Nav2 em execução</h2>
<p>O novo trabalho acrescenta navegação automática por meta métrica ao protótipo. O agente permanece a cadeira NARA. A HMI definitiva do GIPAR e a branch AULO-LLM foram preservadas. Os launch files antigos também foram mantidos: o novo modo autonomy utiliza research_navigation.launch.py.</p>
<table><tr><th>Componente</th><th>Entrada e saída</th><th>Responsabilidade</th></tr>
<tr><td>Odometria diferencial</td><td>Movimento das rodas → pose e velocidade em odom</td><td>Estimar deslocamento acumulado. Escorregamento e erros de parâmetros podem produzir drift.</td></tr>
<tr><td>SLAM Toolbox</td><td>LaserScan + poses via TF → OccupancyGrid e map → odom</td><td>Construir mapa 2D e ajustar localização por correspondência de varreduras e otimização de poses [17].</td></tr>
<tr><td>Nav2</td><td>Mapa, localização, sensores e NavigateToPose → rota e Twist</td><td>Planejar e executar chegada, com feedback, recuperação e cancelamento.</td></tr>
<tr><td>VLM / LLM</td><td>Imagens e registros espaciais → propostas e interpretação</td><td>Reconhecer conceitos e consultar observações; não substituir a medição geométrica.</td></tr></table>
<pre>Δs = (Δs_direita + Δs_esquerda) / 2
Δθ = (Δs_direita − Δs_esquerda) / distância_entre_rodas
map → odom → robot_footprint → sensores</pre>
<p>Na configuração implementada, Navfn usa A* sem permitir travessia de espaço desconhecido. DWB opera a 20 Hz, com limites de 0,25 m/s e 0,4 rad/s. O footprint assimétrico é conservador em relação às colisões do modelo. A grade tem resolução de 5 cm. Há apenas um ensaio curto validado; os parâmetros ainda precisam de avaliação em portas, curvas, rampas e cenários dinâmicos.</p>
<p>A interface transforma a grade e a rota do frame map para odom antes da sobreposição à nuvem. A nuvem 3D continua em odom: não foi reotimizada por um grafo de poses. Ter SLAM 2D ativo não torna automaticamente a reconstrução RGB-D um SLAM 3D.</p>

<div class="page"></div><h2>18. Cena, interface e contratos da segunda etapa</h2>
<p>As mesas agora têm pernas; as cadeiras têm assento, encosto e quatro pernas; os bancos de descanso também têm encosto e suportes. As peças possuem visual e colisão correspondentes. Foram mantidos os seis ambientes, os corredores, as rotas alternativas, a porta estreita, as rampas, os degraus e o objeto pequeno. A verdade de referência do cenário permanece separada da percepção.</p>
<p>A câmera simulada foi reposicionada à frente no base_link, em (0,80; 0; 1,34) m, com pitch de 0,12 rad para baixo. O reposicionamento reduz a visão da própria cadeira. Não se trata da calibração de uma montagem física real. A fusão RGB-D passou a usar voxels de 7 cm e amostragem a cada quatro pixels, em worker geométrico independente da inferência visual.</p>
<figure><img src="evidence/navigation/interface-desktop.png"><figcaption>Figura 6 — Interface local da versão 2: nuvem observada, grade SLAM, formulário de missão Nav2 e estado da navegação. O mapa conhecido permanece parcial.</figcaption></figure>
<figure><img src="evidence/navigation/chairs-closeup.png"><figcaption>Figura 7 — Móveis compostos na referência 3D do cenário. Esta imagem mostra a geometria conhecida do mundo, não o resultado da interpretação do VLM.</figcaption></figure>
<table><tr><th>Contrato</th><th>Conteúdo</th></tr>
<tr><td>GET /api/navigation</td><td>Estado, ativação lifecycle, parada travada, feedback, grade, rota e map_to_odom.</td></tr>
<tr><td>POST /api/navigation/goal</td><td>x, y em metros e yaw em radianos. Rejeita metas fora do mapa, regiões desconhecidas e ocupação sob a cadeira.</td></tr>
<tr><td>GET /api/navigation/export.zip</td><td>map.yaml, map.pgm e metadados. Não inclui pose graph nem configura carregamento automático.</td></tr>
<tr><td>GET /api/mapping/keyframe.npz</td><td>RGB, profundidade em metros, intrínsecas, transformação e timestamp.</td></tr></table>

<div class="page"></div><h2>19. Parada, cancelamento e evidência Nav2</h2>
<pre>/noblenara/alfa/cmd_vel/raw    ← controlador e recuperações Nav2
/noblenara/alfa/cmd_vel/safe   ← Collision Monitor
/noblenara/alfa/cmd_vel        ← gateway com trava e watchdog
/noblenara/alfa/navigate_to_pose ← ActionClient assíncrono</pre>
<p>A parada publica zero pelo gateway, invalida a época de movimento e solicita cancelamento assíncrono. Metas aceitas após parada, timeout ou substituição são canceladas. O envio tem prazo de confirmação de cinco segundos. Novas metas exigem LiDAR recente, mapa disponível e navigator ativo; a liberação não retoma a missão antiga. As velocidades recebidas também são limitadas e valores não finitos são descartados.</p>
<table><tr><th>Verificação</th><th>Resultado medido</th><th>Interpretação</th></tr>
<tr><td>Chegada</td><td>{nav['arrival']['status']}; meta ({nav['requested_target']['x']}; {nav['requested_target']['y']}) m; erro {nav['arrival_error_m']:.3f} m</td><td>Erro estimado usando odometria e transformação do mapa; dentro da tolerância de 0,25 m. Não foi medido por um rastreador externo.</td></tr>
<tr><td>Tempo da segunda missão</td><td>{nav['duration_wall_s']:.2f} s</td><td>Missão curta após cancelamento; não equivale à travessia completa do campus.</td></tr>
<tr><td>Cancelamento e exclusão do controle manual</td><td>canceled; manual durante navegação HTTP {nav['manual_during_nav_http']}</td><td>A ação encerrou e comandos concorrentes foram recusados.</td></tr>
<tr><td>Trava e região desconhecida</td><td>Meta travada HTTP {nav['goal_while_stopped_http']}; fora do mapa HTTP {nav['unknown_goal_http']}</td><td>As duas situações impediram o despacho de metas.</td></tr>
<tr><td>Resposta HTTP da parada</td><td>{nav['stop_http_latency_ms']:.2f} ms</td><td>Não mede atraso ponta a ponta, desaceleração ou tempo de frenagem física.</td></tr>
<tr><td>Interface</td><td>{len(browser['errors'])} erros JS; sem overflow desktop/celular</td><td>Passagem de navegador com capturas; não é um estudo de usabilidade.</td></tr>
<tr><td>Testes automatizados</td><td>13 testes passam no contêiner ROS</td><td>Incluem footprint, célula desconhecida, aceitação tardia, velocidades inválidas, projeção, revisão e planejamento de referência.</td></tr></table>
<p>O primeiro ensaio da chegada identificou tolerâncias distintas entre DWB e SimpleGoalChecker: o controlador parava antes do critério de chegada e iniciava recuperações. Os dois critérios foram alinhados em 0,25 m; o ensaio anterior foi preservado como diagnóstico de integração. Não se deve usar essa sequência como taxa de sucesso de um benchmark final.</p>
<p>Também foram corrigidas a comunicação DDS entre contêineres e a inicialização lifecycle com relógio simulado. O runner da pilha de navegação usa usuário, rede, IPC e namespace de PID do host e um perfil UDP. A ativação aguarda cinco segundos para recepção de /clock. A compatibilidade deve ser revalidada em outra máquina.</p>
<div class="note">Esta é uma trava de software experimental. Não há certificação ou garantia de tempo real rígido, teste embarcado ou demonstração de frenagem segura com usuário. Um watchdog independente na atuação e uma parada física permanecem necessários para a transição ao hardware.</div>

<div class="page"></div><h2>20. Mapear antes usando VLM: alternativa de pesquisa</h2>
<p>A alternativa mais coerente à preferência por visão é separar a coleta do ambiente das missões. Primeiro, registram-se imagens RGB-D e poses; depois, corrige-se a geometria, associam-se instâncias e rótulos, revisa-se a semântica e congela-se uma versão do mapa. O operador passa a consultar lugares conhecidos por descrição. Obstáculos novos ainda precisam de percepção online.</p>
<table><tr><th>Referência</th><th>Ideia útil</th><th>Situação nesta entrega</th></tr>
<tr><td>RTAB-Map [4]</td><td>Base visual/RGB-D para localização, reconstrução e correção por fechamento de loop.</td><td>Alternativa recomendada para experimento; não instalada ou executada.</td></tr>
<tr><td>VLMaps [18]</td><td>Ancorar características visuais e linguísticas em reconstrução 3D e consultar o mapa por linguagem.</td><td>Referência para o mapa prévio consultável; sem port ROS/Gazebo entregue.</td></tr>
<tr><td>ConceptGraphs [1]</td><td>Representação 3D de objetos e relações semânticas.</td><td>A lista atual de observações ainda não equivale ao grafo completo do método.</td></tr>
<tr><td>VLFM [3]</td><td>Selecionar fronteiras usando pistas semânticas.</td><td>Alternativa à exploração heurística; não usa apenas legendas ou ultrassom para medir o mapa.</td></tr>
<tr><td>Rüdt et al., 2026 [19]</td><td>Combinar geometria SLAM, segmentação, associação e raciocínio visual multivista sobre propriedades contextuais.</td><td>Trabalho industrial recente para orientar revisão de literatura; sem transferência de seus resultados numéricos à NARA.</td></tr></table>
<pre>Coleta RGB-D → SLAM / poses corrigidas → fusão 3D
→ instâncias multivista → VLM: conceitos e relações
→ revisão humana → mapa versionado
→ LLM: consulta e proposta → validação / aprovação → Nav2</pre>
<p>O protótipo acrescenta um coletor offline que não movimenta o robô. Foram salvos cinco keyframes. Cada arquivo NPZ contém rgb, depth_m, intrinsics, optical_to_fixed, stamp_s e frame_id. As poses são provenientes de odom, sem correção retrospectiva. A conversão para os formatos dos métodos publicados e a reintegração após fechamento de loop não foram implementadas.</p>
<p>A comparação científica deve manter iguais o ambiente, as tarefas e o controlador. Um desenho possível compara: teleoperação; Nav2 com seleção geométrica; mapa visual sem semântica; mapa visual com VLM e revisão. Uma ablação sem VLM sobre o mesmo mapa geométrico ajuda a separar o benefício semântico do simples benefício de possuir um mapa melhor.</p>
<p>Registre cobertura, ATE/RPE com referência externa, erro de localização de objetos, precisão e recall de rótulos, sucesso, comprimento da rota, intervenções, latências p50/p95 e NASA-TLX. Separe o custo de construir o mapa do custo de navegar nele. Meça ainda o efeito de mudanças de iluminação, objetos pequenos, oclusão, passagens estreitas e alterações posteriores ao mapeamento.</p>

<div class="page"></div><h2>21. Reprodução, limites e referências adicionais</h2>
<pre>./nara-sim/run_sim.sh research alfa
./nara-sim/run_sim.sh agent alfa
./nara-sim/run_sim.sh autonomy alfa
# Não iniciar instâncias duplicadas se os contêineres já estiverem ativos.

python3 nara-sim/tools/record_rgbd_dataset.py \\
  --output /tmp/nara-coleta-01 --frames 30

# Ensaio que movimenta o robô: somente no simulador.
python3 nara-sim/tools/verify_navigation.py
# Executar depois do ensaio, pois também testa parada/liberação:
node nara-sim/tools/verify_navigation_ui.cjs</pre>
<p>Detalhes operacionais estão em docs/nara-slam-nav2-e-mapeamento-visual.md. As evidências da versão 2 estão em docs/evidence/navigation. O mapa SLAM exportado é estático e parcial; o launch ativo continua construindo mapa. O carregamento com map_server e AMCL, o SLAM RGB-D corrigido, as arestas de acessibilidade, a navegação semântica aprovada pelo chat e a exploração Nav2 de fronteiras continuam pendentes.</p>
<p>A presença de uma rampa ou de uma cadeira reconhecida visualmente não certifica passagem para uma pessoa com deficiência motora. Ainda são necessárias medidas de largura, inclinação, desníveis, folgas, cobertura dos sensores e revisão dos critérios. Estes limites devem acompanhar qualquer apresentação científica dos resultados.</p>
<ol start="17" class="refs">
<li>MACENSKI, S.; JAMBRECIC, I. SLAM Toolbox: SLAM for the dynamic world. JOSS, 2021. <a href="https://github.com/SteveMacenski/slam_toolbox">Repositório oficial e descrição do algoritmo</a>.</li>
<li>HUANG, C.; MEES, O.; ZENG, A.; BURGARD, W. Visual Language Maps for Robot Navigation. <a href="https://arxiv.org/abs/2210.05714">arXiv:2210.05714</a>; <a href="https://github.com/vlmaps/vlmaps">Código dos autores</a>.</li>
<li>RÜDT, M. et al. Vision-Language Model Reasoning for Contextual Semantic Mapping in Intralogistics. 2026, versão de 30/06/2026; aceito na ETFA segundo os autores. <a href="https://arxiv.org/abs/2606.24814">arXiv:2606.24814</a>.</li>
</ol>
'''
base=base.replace('</body></html>',append+'</body></html>')
base=re.sub(r'<table>\s*<tr>(.*?)</tr>',r'<table><thead><tr>\1</tr></thead><tbody>',base,flags=re.S)
base=base.replace('</table>','</tbody></table>')
base=base.replace('</style>','thead{display:table-header-group;break-after:avoid} table{break-inside:avoid}</style>')
(DOCS/'relatorio-nara-mapeamento-3d-v2.html').write_text(base)
print('HTML completo da versão 2 gerado')
