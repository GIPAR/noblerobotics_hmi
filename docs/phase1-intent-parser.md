# FASE 1 — Triagem tipada de intenções

Implementada em 23/10/2026, na branch `AULO-LLM`, sobre a baseline `6f55158`.
Escopo: classificação de intenção. Não habilita a IA na HMI, envia metas Nav2,
aciona VLM ou executa movimentos durante os testes.

## Decisão ADR-004

Foi escolhida a gramática nativa do **Ollama local**, com
`format=RobotAction.model_json_schema()`, em vez de instalar Outlines. Essa é
a modalidade de JSON Schema restrito prevista no handoff. O schema também
integra o prompt, e a resposta passa por `RobotAction.model_validate_json()`.
Não há reparo de JSON por regex, remoção de markdown nem execução de texto livre.
Referência: [Structured Outputs do Ollama](https://docs.ollama.com/capabilities/structured-outputs).

O envio do schema ao Ollama já existia na baseline. Esta fase acrescenta a
triagem determinística, invariantes adicionais no modelo, recusa tipada,
telemetria da interpretação e testes de unidade/integração/aceite real.

## Fluxo implementado

1. `node_parse_intent`, em `backend/agent/graph.py`, chama o parser sem acesso a
   atuadores de `backend/agent/intent.py`.
2. Paradas (`pare`, `frear`, `socorro`, emergência) têm prioridade e retornam
   `RobotAction(action_type="stop")` sem rede/modelo. Os limites de palavras
   evitam interpretar `parede` como `pare`.
3. Instruções lineares simples usam a distância do texto: `ande 2 metros`,
   `avance 1,5 m`, `recue 50 cm`, números por extenso e o limite de 10 m já
   existente. Sem distância, a instrução linear simples mantém o padrão
   explícito de 1 m. Medidas inválidas, unidades incompatíveis, múltiplas
   instruções e direções conflitantes são recusadas, nunca truncadas para 1 m.
4. Outras intenções consultam `qwen2.5:3b`, configurável por `NARA_LLM_MODEL`,
   em `OLLAMA_BASE_URL`, com schema, temperatura zero e limites de contexto e
   saída. A requisição tem timeout de conexão/leitura de 3/30 s.
5. Campos extras, parâmetros não finitos, coerções de strings numéricas e
   distâncias inválidas são rejeitados. Movimento linear exige `distance_m`;
   demais ações não podem carregar uma distância. Se o modelo propuser um
   movimento linear, distância e direção são novamente ancoradas no pedido.
6. JSON inválido, resposta incompleta, falha de transporte ou violação do schema
   retornam um **RobotAction válido, de tipo `chat`, com recusa explícita**.
   `intent_error` faz o grafo responder diretamente, sem outra inferência e
   sem seguir para segurança/executor. Não se retorna `action_plan=None` por
   falhas de interpretação.

O estado registra `intent_source`, `intent_error` e `intent_latency_ms`, e a
decisão fica disponível no adaptador ROS. O parser apenas classifica; a parada
física, os vetos e a execução continuam pertencendo às camadas próprias. Uma
palavra explícita de emergência é tratada conservadoramente como parada, mesmo
quando aparece junto de outra instrução.

## Verificação

### Unidade, sem Ollama nem ROS

```bash
python3 -m unittest discover -s tools -p test_intent_parser.py -v
```

Onze testes com subcasos cobrem os dez comandos de aceite, unidades/direções,
negativas, limites, JSON/envelopes inválidos, truncamento, timeout, falha HTTP,
campos extras, NaN/inf e parâmetros inventados pelo modelo. Cada saída é
novamente conferida com `RobotAction.model_validate()`.

A classificação de parada foi medida em 500 chamadas locais: p95 de
aproximadamente **0,004 ms** no teste desta máquina. Esse valor não inclui
latência da interface, fila de atendimento nem frenagem física; não é uma
garantia de tempo real rígido.

### Integração com o grafo real

`nara-sim/tests/test_intent_graph.py` usa o nó e o grafo reais com transporte e
adaptador de robô simulados. Verifica parada tipada, distância de 2 m e recusa
que chega à resposta sem chamar executor ou tentar outro LLM.

A regressão em contêiner descartável, somente leitura e sem rede passou:
**107 testes em `nara-sim/tests` e 18 em `tools`**, totalizando 125. Nenhum
servidor da HMI, Gazebo ou executor ROS foi iniciado.

### Aceite com o Qwen instalado, sem robô

```bash
python3 tools/check_phase1.py --output /tmp/nara-phase1-live.json
```

Resultado observado em 23/10/2026: **10/10 objetos tipados válidos e 10/10
classificações esperadas**, sem recusas no conjunto de aceite:

| Comando | Tipo | Distância | Origem |
| --- | --- | --- | --- |
| pare a cadeira | stop | — | determinística |
| frear | stop | — | determinística |
| socorro | stop | — | determinística |
| ande 2 metros | forward | 2 m | determinística |
| avance 1,5 m | forward | 1,5 m | determinística |
| recue 50 cm | backward | 0,5 m | determinística |
| vire à esquerda | turn_left | — | Qwen/Ollama |
| descreva o que a câmera vê | describe_scene | — | Qwen/Ollama |
| explore o laboratório | explore | — | Qwen/Ollama |
| quais objetos já foram mapeados? | query_map | — | Qwen/Ollama |

As três paradas levaram 0,006–0,086 ms; as quatro consultas reais ao Qwen
levaram aproximadamente 0,30–2,54 s nesta execução. O modelo não precisa
responder em 50 ms para reconhecer uma parada: essa decisão o antecede.

Esses resultados comprovam o critério no conjunto testado e o tratamento das
falhas ensaiadas. Não comprovam acerto semântico universal do modelo. A
validade do JSON também não significa que uma ação seja segura ou executável.

## Próxima fase

A FASE 2 continua pendente: despacho semântico Nav2 e seus próprios ensaios.
`NARA_AI_ENABLED` permanece desativado por padrão. A baseline não recebeu
novo commit nem push automaticamente nesta fase.
