# Exploração, capturas e detector — 28/09/2026

Implementação na branch AULO-LLM. Interface visual preservada.

## Diagnóstico

A contagem de 29 imagens não era um limite configurado. O Ollama estava
indisponível e o pipeline arquivava a imagem apenas depois da resposta do VLM.
Em outra falha observada, o kernel encerrou RTAB-Map por falta de memória
(17:12:46, PID 1060102, aproximadamente 4,15 GiB de RSS). Nav2 continuou vivo,
mas a transformação map→odom parou de atualizar. Nenhuma troca de modelo
visual resolveria esses dois problemas de infraestrutura.

## Alterações

- Captura arquivada antes de consultar modelos, com pose, timestamp e visita.
  Análise posterior enriquece o mesmo ID, sem associá-lo à posição atual.
- YOLOX-s COCO via OpenCV DNN integra o grafo de percepção como ObjectDetector.
  Limiar de score 0,65; caixas projetadas com RGB-D e TF. A classificação VLM
  continua fornecendo contexto, mas não cria sozinha novos marcadores de objetos.
- Evidência do detector entra no histórico usado pelo LLM: rótulos, scores e
  origem. Objetos precisam de três vistas independentes consistentes para
  passar a multi_view_supported; os candidatos não autorizam navegação semântica.
- Sem Ollama, fotos e evidências do detector são conservadas como detector_only;
  falha fica explícita e há intervalo entre tentativas. Isso não significa que
  todas as capturas antigas serão reprocessadas automaticamente.
- Síntese do lugar usa worker separado, classes propostas por vista e votos.
  Ao deixar a região, observações pendentes abaixo da cadência de três novas
  vistas podem disparar síntese. Nomeação continua sendo hipótese revisável.
- Exploração considera o trajeto percorrido, não só metas alcançadas. Evita
  escolher destinos a menos de 0,8 m de vistas percorridas, inclusive no fallback.
  Voltar por um corredor para alcançar outra sala continua permitido.
- Falha de scan ainda bloqueia a atuação imediatamente na ponte independente.
  Cancelamento da meta espera falha persistente, evitando reinícios por jitter.
- RTAB-Map: memória de trabalho de 200 nós, dados antigos no banco; amostragem
  espacial de 0,25 m/0,2 rad, filtragem de posições próximas e profundidade
  compactada. O processo reinicia após falha. Isso não garante limite absoluto
  de RAM nem elimina a necessidade de relocalização e verificação dos sensores.

## Ensaio no Gazebo

Seis minutos, com parada explícita automática ao fim. Sem alterar geometria
do mundo, sem usar ground truth na seleção de metas e sem afrouxar o veto de
colisão. Simulação reiniciada antes do ensaio; banco e observações existentes
preservados. Não é comparação controlada com a sessão anterior.

| Medida | Resultado |
|---|---:|
| Distância acumulada no mapa | 47,542 m |
| Metas enviadas / alcançadas | 13 / 9 |
| Capturas antes / depois | 30 / 81 |
| Novas análises VLM concluídas | 51 |
| Células de trajetória distintas, grade de 0,5 m | 110 |
| Entradas / reentradas nessas células | 116 / 6 |
| Fração de reentradas | 5,2% |
| Mediana das latências YOLOX amostradas | 481 ms |
| Mediana do pipeline de percepção amostrado | 3,855 s |

Latências são amostras periódicas do último job, não um benchmark por frame.
Reentradas dependem da discretização e podem incluir jitter de localização.
110 células percorridas não equivalem a 110 células de cobertura visual nem a
cobertura completa do museu. Houve pausas por bloqueio e retomadas por replanejamento;
o contador específico de manobras de recuperação permaneceu zero.

YOLOX sugeriu banco em view-72, view-73 e view-78 (scores 0,8722; 0,8383;
0,6650). Inspeção manual de view-72 confirmou bancos visíveis. A fusão conservou
um candidato com duas evidências independentes localizadas; não foi promovido
a objeto confirmado. Não foi medida precisão/recall. Vários objetos CAD não
foram detectados; portas e bebedouro não pertencem ao vocabulário COCO.

A síntese revisada, testada isoladamente com o histórico real da region-4,
produziu Corredor Estreito com suporte declarado pelo modelo. Esse replay não
alterou o mapa vivo; o gateway final executa a mesma síntese em novas análises
e ao fechar regiões. Após carregar a versão final, a region-4 recebeu automaticamente o nome Corredor Estreito no mapa vivo; a region-5 permaneceu desconhecida. O ensaio
de movimento ocorreu antes do último ajuste do prompt e do fechamento de região.

## Evidências e limites

- evidence/exploration-yolo-coverage.json: série temporal completa.
- evidence/yolo-map-after-trial.json: mapa semântico ao fim, sem nuvem pesada.
- evidence/corridor-summary-audit.json: entrada e saída da síntese isolada.
- test_perception_resilience.py: falha de modelo, captura imutável, NMS,
  cobertura e rejeição de síntese cujas imagens mudaram de região.

Ainda falta treinar/avaliar detector nas classes específicas do laboratório,
medir cobertura contra um mapa de referência exclusivamente de avaliação e
ensaiar longas sessões para aferir memória. O baseline já está integrado e
substituível via ObjectDetector; não houve treinamento personalizado nesta etapa.

## Fontes e reprodução

- [OpenCV Zoo — YOLOX](https://github.com/opencv/opencv_zoo/tree/main/models/object_detection_yolox).
- [RTAB-Map — parâmetros oficiais](https://github.com/introlab/rtabmap/blob/master/corelib/include/rtabmap/core/Parameters.h).
- [RTAB-Map ROS — gerenciamento do mapa](https://github.com/introlab/rtabmap_ros/blob/ros2/rtabmap_util/src/MapsManager.cpp).

Instale pesos com `bash nara-sim/tools/download_detector.sh`. Inicie com
`bash nara-sim/tools/start_research_stack.sh`. O instalador verifica SHA-256.
Para repetir o ensaio: `python nara-sim/tools/verify_exploration_live.py --duration 360 --output docs/unified/evidence/exploration-yolo-coverage.json`.
