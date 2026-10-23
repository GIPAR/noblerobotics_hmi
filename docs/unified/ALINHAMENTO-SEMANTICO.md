# Alinhamento do mapeamento semântico da NARA

Revisão em 28/09/2026, branch `AULO-LLM`. Este documento distingue código existente, evidência de teste e evolução proposta. Não registra treinamento de detector nem validação física que ainda não ocorreram.

## Atualização de implementação

O detector YOLOX, o arquivamento antes da inferência, a síntese ao deixar regiões e a seleção de vistas baseada no trajeto foram implementados e ensaiados. Resultados e limites em [EXPLORACAO-YOLO.md](EXPLORACAO-YOLO.md). A auditoria abaixo registra a etapa anterior.

## Decisão de escopo

A operação deve exibir o ambiente observado pelos sensores. A malha CAD da própria NARA continua útil como representação do robô. A planta pronta do Gazebo é apenas uma sobreposição opcional para depuração; não deve ser usada como evidência de percepção ou como conhecimento prévio do planejador na avaliação de exploração desconhecida.

O protótipo usa ROS 2 Jazzy, Gazebo Harmonic, RTAB-Map RGB-D, Nav2, FastAPI, LangGraph e modelos locais via Ollama. O mapa para navegação é uma grade 2D; a visualização RGB-D e as posições de objetos são tridimensionais. A odometria das rodas estima deslocamento; SLAM e TF fornecem a referência espacial corrigida.

## Auditoria do código atual

| Requisito | Estado observado | Limite importante |
|---|---|---|
| Capturas com contexto de origem | `VisitMemory.reserve` associa timestamp, `visit_id` e `region_id`; a percepção é assíncrona | Atraso do VLM não pode mover a captura para o local atual do robô |
| Porta como mudança de local | Porta estrutural RGB-D confirmada e travessia geométrica do vão criam a transição | Detector atual calibrado para molduras azul-cinza do museu; ver uma porta não significa atravessá-la |
| Histórico multivista | `summary_input` reúne até 20 vistas selecionadas; resumo pode começar com três vistas independentes | Contagem de imagens não prova diversidade nem correção das descrições |
| Inferência do local | LLM produz hipótese, descrição e IDs de evidências; aceita desconhecido | Hoje é incremental, disparada pela percepção; fechamento obrigatório ao sair exige evento/fila explícitos |
| Reutilização de lugar | Há ligações entre lados de portas, visitas e associação por partição espacial | Revisita pela mesma porta é mais delimitada; entrada por outra porta e ambientes abertos exigem ensaios adicionais |
| Coordenadas | RGB-D, intrínsecos, TF da captura e ancoragem no grafo de poses do SLAM; Nav2 usa frame map | Presença desses mecanismos não certifica erro métrico ou consistência de todos os registros após fechamento de loop |
| Destino semântico | `node_semantic_goal` seleciona ID de objeto e procura pose livre de aproximação | Ainda não há resolução completa de lugar + objeto + relação espacial; “corredor perto do bebedouro” não está validado |
| Objetos | Propostas VLM localizadas por profundidade e suporte de múltiplas vistas | Não existe detector YOLO treinado para este mundo nem fusão detector/VLM validada |
| Segurança e distância | Intenções tipadas, medição por odometria, ponte independente de atuação e parada | Relato de bloqueio existe; associar sempre rótulo visual atual ao setor/distância ainda requer contrato explícito |

Arquivos principais: `nara_visit_memory.py`, `nara_semantic_memory.py`, `nara_rgbd_mapping.py`, `nara_mapping.py`, `nara_navigation.py`, `backend/agent/graph.py` e `core/safety_bridge.py`.

## Fluxo pretendido para o básico bem feito

1. Iniciar um lugar com ID estável e nome provisório. Guardar cada captura com pose, relógio, mapa, visita, imagem e origem das evidências.
2. Selecionar vistas por deslocamento, rotação e novidade. Evitar que vinte imagens quase iguais sejam contadas como vinte confirmações independentes.
3. O VLM descreve evidências; o LLM agrega vistas e mantém uma hipótese revisável. Geometria alongada e distribuição espacial também podem sustentar “corredor”. O texto sozinho pode repetir um erro visual.
4. Uma porta observada é um candidato de passagem. Só a travessia confirmada fecha a visita anterior e abre outra. Entrada/saída são papéis relativos à visita, não duas portas diferentes por definição.
5. Na transição, agendar a síntese do lugar anterior sem bloquear a navegação. Preservar o histórico e aceitar “local ainda desconhecido”. O mesmo lugar pode receber novas evidências em visitas posteriores.
6. Ao voltar por passagem conhecida, reutilizar o ID do lugar. Uma nova visita não é um novo lugar. Transições sem portas ficam explicitamente fora do primeiro critério de aceite, com extensão futura para passagens abertas.
7. Resolver linguagem em IDs de lugar e objeto, relação espacial e uma pose livre de aproximação. Confirmar atualidade do mapa, localização, clearance e possibilidade de rota antes do despacho Nav2.

O objetivo “perto do bebedouro” deve resultar em uma pose de aproximação acessível à cadeira, nunca no centro geométrico do objeto. Se existem vários corredores/bebedouros, resolver pelas evidências ou pedir esclarecimento. Se o bebedouro não foi observado com suporte suficiente, informar isso.

## Detector treinado, VLM e dados sintéticos

Um detector pré-treinado pode reconhecer objetos simulados. Há dois problemas separados: classe ausente no vocabulário e diferença de aparência entre renderização e fotografias. COCO tem cadeira, banco e mesa de jantar, mas não uma classe de bebedouro ou porta. YOLO é uma família de modelos; as classes dependem dos pesos/dataset. Fonte: [lista oficial COCO](https://docs.ultralytics.com/datasets/detect/coco/).

Antes de treinar, medir um baseline com quadros da câmera simulada. Selecionar poucas classes ligadas às tarefas, em vez de catalogar cada malha do mundo. Avaliar um detector pré-treinado e, para classes ausentes, um detector de vocabulário aberto ou ajuste supervisionado. A API YOLO-World permite definir classes por texto; isso não garante detecção correta no Gazebo. Fontes: [YOLO-World](https://docs.ultralytics.com/models/yolo-world/), [treinamento personalizado](https://docs.ultralytics.com/modes/train/).

Quando necessário, ajustar pesos pré-treinados usando imagens RGB da perspectiva e altura da ZED simulada. Variar trajetórias, distância, ângulo, iluminação, materiais, oclusões e disposição dos objetos. Incluir negativos, inclusive painéis semelhantes a portas. Separar treino/validação/teste por episódios e cenários; quadros consecutivos do mesmo passeio não devem ficar distribuídos aleatoriamente entre os conjuntos. Para alegações de transferência, incluir avaliação em imagens reais e objetos/configurações não vistos. Variação de domínio é uma estratégia apoiada por [Tobin et al., 2017](https://arxiv.org/abs/1703.06907); não substitui a medição de generalização.

É válido usar a verdade do simulador para gerar rótulos de treinamento e medir erro, desde que essas informações não sejam fornecidas à percepção/navegação durante o ensaio. Saber onde o Gazebo colocou um objeto e apresentá-lo como “detectado” invalidaria essa avaliação.

A interface futura do detector deve retornar classe, score, caixa/máscara, timestamp, frame, identificador e versão do modelo. A fusão geométrica atribui posição e incerteza; observações associadas espacialmente atualizam o mesmo objeto. Preservar evidências por fonte e não promover uma legenda isolada a fato. Concordância entre detector e VLM pode ajudar, mas os erros podem ser correlacionados. Discordância deve manter hipótese pendente, não obrigar o VLM a dar a última palavra.

OpenCV permanece útil para calibração, geometria, rastreamento e pré-processamento. Ele não fornece, por si só, uma classe aprendida de bebedouro.

## Conversação, bloqueios e orquestração

O LLM interpreta intenção, escolhe ferramentas, consulta a memória, resolve ambiguidades e explica o resultado. Sensores e controladores fornecem números e autorização. A resposta deve distinguir “obstáculo à frente” de “parede confirmada visualmente”. Uma legenda antiga sem alinhamento temporal/espacial não deve nomear o obstáculo atual.

Proposta de evento de bloqueio: motivo, comando/mission_id, distância solicitada, distância percorrida, distância ao obstáculo, referência dessa medida (sensor ou envelope da cadeira), setor, timestamps e evidência visual opcional. A ponte para imediatamente sem esperar o texto do LLM. A verbalização usa o evento e pode cair para uma mensagem determinística.

LangGraph coordena diálogo, percepção, memória e execução com estados e eventos observáveis. Isso não exige um LLM diferente para cada função: módulos de percepção geométrica e segurança podem ser determinísticos. A malha de segurança continua fora da inferência e tem poder de veto.

## Fases propostas e critérios verificáveis

| Fase | Entrega | Aceite |
|---|---|---|
| 1 — Identidade e coordenadas | Corredor + uma sala + porta, históricos separados e resumo na saída | Várias idas/voltas preservam dois IDs; capturas VLM atrasadas continuam no histórico correto; erro de porta/objeto medido no frame map |
| 2 — Navegação por lugar | Resolver `place_id` em pose observada livre | “Vá ao corredor” chega a uma pose válida do corredor; destino ambíguo pede esclarecimento; mapa não relocalizado bloqueia despacho |
| 3 — Percepção substituível | Contrato de detector, baseline e eventual ajuste para poucas classes | Precisão/recall por classe, erro métrico e latência medidos em episódios reservados; nenhum rótulo é aceito só por ser conhecido no arquivo do mundo |
| 4 — Referência relacional | Lugar + objeto + pose de aproximação | “Corredor perto do bebedouro” resolve evidências existentes, evita o centro ocupado e valida a rota; ausência ou ambiguidade é explicitada |
| 5 — Generalização | Passagens abertas, novas portas e transferência física | Ensaios reservados por ambiente; revisão de calibração, sensores, footprint, frenagem e comunicação no hardware real |

Não é correto prometer que a passagem para a cadeira real exige somente trocar configuração. Contratos comuns reduzem alterações de software, mas drivers, sincronização, calibração, parâmetros físicos e validação permanecem necessários.

O trabalho [HOV-SG](https://arxiv.org/abs/2403.17846) é uma referência próxima para hierarquias de ambientes e objetos voltadas à navegação por linguagem. Serve como fundamentação e comparação, não como evidência de que esta implementação já reproduza seus resultados.
