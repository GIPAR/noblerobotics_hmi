# Percepção ativa e registro do puxador — 14/11/2026

## Resultado desta rodada

A bancada 27 reuniu três vistas visualmente confirmadas do puxador com separação máxima entre origens ópticas de 1,13564 m e paralaxe de 0,58362 rad. Quatro metas de observação e a aproximação final foram executadas pelo Nav2. A chegada final foi aceita com erro de 0,009444 m e 0,010545 rad no mapa, sob os limites de 2 cm/0,02 rad. **Não houve pegada**: o exame recente da trajetória dos dedos encontrou espaço não observado e impediu aproximação e fechamento.

Este resultado não aprova a missão manual inteira nem demonstra confiabilidade estatística. As rodadas 25 e26 anteriores falharam na confirmação de três vistas do puxador, apesar de o Nav2 alcançar, respectivamente, duas e cinco metas de observação. Todas as falhas foram preservadas. Não foram usados nomes, posições de objetos ou cores do mundo para selecionar metas.

## Selecionar uma nova vista, em vez de contar fotos

`nara_handle_approach.inspection_candidates` usa o puxador localizado, a normal observada, a ocupação do mapa, a pose e a calibração real da câmera. Propõe posições com deslocamento da origem óptica de pelo menos 25 cm e mudança angular de pelo menos 0,20 rad. Os endpoints devem comportar toda a cadeira com margem 12 cm, ficar no lado observado da superfície e enquadrar os pontos visíveis do puxador dentro de uma borda de 8% da imagem.

Essas são hipóteses de observação. Enquadramento não prova ausência de oclusão, e uma célula livre não prova a existência de uma rota. O Nav2 consulta o caminho e executa a meta; uma nova imagem precisa confirmar o ganho. O planejador foi ligado ao verificador isolado pela opção `--parallax-scan`; **a sequência automática de inspeção ainda não foi integrada ao orquestrador da HMI principal**.

`handle_view_diversity` registra separação e paralaxe das origens ópticas efetivas. Mudar apenas o yaw não cria automaticamente nova superfície observada. Uma câmera deslocada do centro da base pode, contudo, transladar durante um giro: o cálculo usa sua origem calibrada, e não presume baseline zero. Três vistas e uma baseline grande continuam sem provar faces opostas ou geometria completa de pegada.

## Dois erros de registro corrigidos

1. As vistas de um puxador eram reposicionadas usando a última âncora da porta. Agora cada vista mantém sua origem e âncora próprias; snapshots aplicam cada correção uma vez, sem substituir a evidência bruta por uma cópia já otimizada.
2. Uma foto fica congelada enquanto o consultor infere. Se o grafo otimiza nesse intervalo, comparar o novo pacote bruto com a observação anterior já otimizada pode fragmentar a identidade. Agora ambos são comparados no mesmo grafo atualizado, preservando pacote e âncora originais para futuras correções.

As duas regressões falharam antes da correção. A suíte final tem **528 testes aprovados**, dois avisos FastAPI conhecidos. A associação conserva o limite de 8 cm e não força uma resposta positiva do modelo.

O verificador grava `slam-graph-before-N.json` e `slam-graph-after-N.json`, além da imagem, profundidade, calibração, TF, propostas refinadas e resposta real do consultor. Um replay compara o método anterior e o atual na fronteira `ClosedDoorObservations.add`. **Na rodada 27, a âncora não mudou durante as inferências e ambos os métodos produziram contagens iguais. Portanto não se atribui o sucesso 27 causalmente à correção de concorrência do SLAM.** Os testes de regressão cobrem a mudança de âncora; essa execução física não a exercitou.

## Alcance sem observabilidade suficiente

Depois da chegada 27, o verificador usou profundidade com idade 0,058 s. Resultado: 23.090 amostras livres, 65.870 desconhecidas, nenhuma próxima de superfície, 139 poses amostradas. O primeiro waypoint já não estava integralmente observado. Referências enviadas: **0 aproximação, 0 fechamento, 6 manutenção da posição medida**. Pico de força 1,994 N em repouso, sem força de pegada. A consulta posterior somente de sensores, sem publicador de atuador, confirmou a limitação com profundidade de 0,122 s.

Um diagnóstico offline com os intrínsecos e a extrínseca efetivamente capturados mostrou que apenas 21,29% dos vértices amostrados dos pads estavam no frustum atual. Variar os offsets de chegada também não forneceu um caminho integralmente observado e uma margem de alcance aprovada nessa grade. Nenhum novo offset foi adotado.

Uma hipótese de inclinar a montagem da câmera para baixo em 0,60 rad colocou todos esses vértices dentro do frustum no cálculo. **Isso não é uma nova imagem ou profundidade**: o script não rotaciona o depth antigo para fingir uma observação e não aprova espaço livre. É necessário validar calibração/montagem, oclusão pelo corpo e novos dados reais do simulador antes de considerar essa solução. A câmera principal não foi inclinada nem reposicionada.

## Verificação independente da projeção

`tools/verify_depth_registration_gazebo.py` constrói uma bancada estática com três câmeras e um plano de referência. A geometria conhecida serve exclusivamente como oráculo de teste; não entra em percepção ou navegação da cadeira. Rede desligada, domínio ROS 216 e partiçãoGazebo própria, sem cadeira/atuadores.

Foram conferidos 21.888 pixels por câmera em yaw −0,5/0/+0,5 rad. Erro no percentil 95: 8,276 mm/0,0011 mm/8,330 mm; erro da normal abaixo de 0,000514 rad. Isso sustenta o uso da profundidade axial com CameraInfo nesse sensor instalado. **Não valida sincronização RGB-D, TF do robô em movimento nem localização global.** Como referência primária, o [código Ogre2DepthCamera do Gazebo Rendering 8](https://github.com/gazebosim/gz-rendering/blob/gz-rendering8/ogre2/src/Ogre2DepthCamera.cc) publica o primeiro canal do buffer no depth; a cópia consultada e seu hash foram arquivados. A medição local continua sendo a evidência sobre a instalação testada.

## Implantação, evidência e próximos passos

As correções de registro foram carregadas no gateway após backup SLAM=done e parada explícita. Mesma pose de odometria 9,907/0,457/−0,238 e mapa 3b11cc8de1704aa686acf4bfc4c621e3; Gazebo/Nav2/ponte principal sem reinício. Braço, câmera e perfis finos da principal não foram alterados. As bancadas foram encerradas após guardar as evidências.

Dados em `nara-sim/evidence/grasp-observability-20261114`: rodadas 25–27, `calibration-1/result.json`, `reach-camera-feasibility.json`, `camera-tilt-feasibility.json`, regressões, fontes com hashes e recarga principal. Consultor instalado e Qwen foram realmente chamados; nenhum novo peso YOLO foi treinado.

Próximo trabalho: escolher uma chegada que combine alcance e observabilidade, resolver o puxador pela identidade/âncora atual após mover a base e conferir a coerência entre o TF congelado no pacote e a pose associada. Depois, aproximar/confirmar pegada, solicitar autorização de tração separada, puxar, soltar/recolher, medir abertura e atravessar. A integração completa na HMI e a cobertura de todos os objetos/revisitas continuam pendentes. AULO-LLM sem commit/push; ProjectZero suspenso.
