# Contornos de batentes e estabilidade visual

O usuário observou regressão: uma diagonal conectava batentes de portas diferentes, rótulos se duplicavam e as marcações desapareciam em movimento. O cenário novo ainda não estava carregado; essas imagens eram do mundo original.

## Diagnóstico e correção

O detector por bordas verificava se havia algum pixel de borda por coluna numa faixa larga entre os dois topos. Uma borda de fundo podia satisfazer essa condição sem formar uma verga entre aqueles batentes. O teste `test_background_edges_do_not_connect_jambs_from_different_doors` reproduziu a associação indevida antes da mudança.

Agora são buscados segmentos retos observados, com suporte ao longo da linha e compatibilidade com os topos dos dois batentes. A posição do topo admite espessura e perspectiva sem reutilizar qualquer borda da faixa. Segmentos verticais colineares, próximos e fragmentados por contraste são reunidos antes da proposta; a validação RGB-D continua indispensável. Não se cortam mais os primeiros doze pares, o que favorecia candidatos à esquerda. A supressão das observações medidas ocorre depois da profundidade, evitando descartar a aresta correta de um batente antes da medida.

Pares geométricos sem medida continuam disponíveis como diagnósticos, mas não são desenhados indiscriminadamente no vídeo. Componentes semânticos ou de detector treinado permanecem hipóteses identificadas. Isso evita os contornos duplicados de paredes/retângulos sem confirmar passagem.

O desaparecimento também tinha uma causa de apresentação: a regra anterior retirava a marcação quando a cadeira se afastava 8 cm ou girava 0,05 rad após a captura. O vídeo continuava, mas a análise ainda estava atrasada. Os extremos de batentes medidos agora são projetados na TF/calibração RGB-D mais recente. Um histórico de até 1,5 s cobre uma falha curta do detector; RGB-D com mais de 0,6 s, transformação inválida e geometria atrás da câmera eliminam a projeção. Objetos e candidatas sem geometria não ficam congelados enquanto a câmera se move.

Esse acompanhamento é **apenas visual**. Não alimenta navegação, não confirma novas portas e não publica transições entre cômodos. O controlador continua exigindo suas observações e verificações atuais.

## Evidência e limites

- 302 testes aprovados, incluindo porta oblíqua, perspectivas diferentes, quatro cores, fundo que gera falsa ligação, projeção após movimento, perda curta de uma porta, dados vencidos e transformação singular.
- Captura RGB-D arquivada `live-door-frame.npz`: dois vãos mantidos; contornos independentes, sem diagonal entre eles. Última amostra do detector ~64 ms. Medidas 1,77 e 1,69 m nessa imagem não constituem uma avaliação de erro contra referência física.
- Verificação de navegador `LIVE_DETECTION_CAMERA_OK`: vídeo não é substituído por snapshots e marcações vencidas desaparecem. O teste intercepta comandos e não movimenta a NARA.
- Implantação: somente gateway reiniciado após parada e backup. Posição preservada: x=2,770; y=6,185; yaw=-2,736. SLAM relocalizado. Cadeira deixada com parada ativa, exigindo “Liberar controle”. Gazebo/Nav2 não foram reiniciados.
- A posição atual do robô não tinha vãos visíveis no momento da checagem final. A manutenção de dois vãos foi verificada na captura arquivada; o ensaio em movimento ao vivo permanece a confirmar pelo operador. Não há garantia de detector universal.

Artefatos: `nara-sim/evidence/door-outline-regression-20261113` (captura, estado, candidatos, imagem anotada, testes e navegador).

## Demais partes do estudo

Foi acrescentado registro de hipóteses de porta fechada ligadas à captura e às âncoras SLAM. Um plano RGB-D não comprova que a profundidade veio do vidro: `depth_is_door_surface=false` e `traversable=false`. O overlay revalida a superfície na imagem atual e na mesma pose. Informações opcionais de mecanismo/puxador continuam hipóteses. Esse registro ainda não inicia um fluxo conversacional nem movimenta a cadeira.

`core/door_access.py` contém a política testada de autenticação de dispositivos cadastrados: hash scrypt, limite de tentativas, vínculo com observação, feedback recente, cancelamento e confirmação por posição. Não expõe senhas/hashes no estado público e não tem interface para motores da cadeira. Ainda não está conectado a endpoints, formulário, dispositivo ROS/Gazebo ou à conversa; portanto a porta por senha ainda não está funcional na demonstração.

A variante `nara_door_lab.world` contém os novos batentes, folhas, juntas, painel e mesa, mas continua separada do mundo usado no site. Abertura automática completa, senha na interface, aproximação ao puxador, confirmações, contato/força do braço e revisão do avatar seguem em implementação. Não usar o arquivo do cenário como percepção ou fonte de coordenadas para a NARA.
