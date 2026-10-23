# NARA HMI: estado do projeto, primeiro marco e direção da IC

Revisão em 16 de outubro de 2026. Branch de trabalho: `AULO-LLM`, no repositório `noblerobotics_hmi`. As referências `main` e `development` foram consultadas sem alteração. O repositório separado `noblenara` permanece somente como referência nesta revisão.

## Conclusão

O projeto tem uma base de interface e integração que merece ser registrada: login original, seleção panorâmica com modelos CAD, cadastro por perfis, câmeras por tópicos, mapa observado e controles. Isso é um marco de engenharia. A aplicação conversacional e a navegação semântica ainda são uma frente experimental, preservada nas fontes e desativada na configuração atual. Não é correto apresentar a interface pronta como prova de autonomia semântica pronta.

O recorte recomendado para a IC é **interação conversacional para navegação supervisionada com memória espacial verificável**. Começar por uma NARA, um andar e poucos lugares/objetos; investigar se linguagem natural apoiada nessa memória ajuda a concluir missões e entender falhas, comparada à interação direta pela interface. A seleção de vários perfis já oferece uma base de expansão, mas coordenação simultânea de uma frota, SLAM colaborativo e treinamento de um VLA não são requisitos para esse primeiro experimento.

Não há evidência para declarar um modelo universalmente melhor para essa aplicação. Há candidatos instalados e referências técnicas para montar uma comparação local. O valor científico virá do recorte, das comparações e das falhas medidas, além da integração.

## O que foi examinado

- Projeto oficial `Projeto PIBIC 2026-2027 - IHC para Agentes Autônomos com LLMs.pdf`, na pasta pessoal de pesquisa.
- Inventário dos guias, fichamentos, dez artigos e livros da pasta `Pesquisa - IC LLMs`; extração dos guias/fichamentos e exame dos artigos pertinentes. Os livros foram identificados como bibliografia, sem alegação de leitura integral nesta revisão.
- Os dois surveys em Downloads: Mienye et al. e Naveed et al.; identificação de versão, publicação, finalidade e limites.
- Código ativo, importações, rotas, grafos LangGraph, configuração de execução, fontes da interface e dependências do primeiro commit.
- Trabalhos primários e documentação oficial online de percepção, representação espacial, navegação por linguagem, questionamento e modelos locais. É uma revisão dirigida, sem protocolo exaustivo de revisão sistemática.
- Build TypeScript/Vite e testes isolados. Servidor, Gazebo e missões de robô não foram iniciados para a revisão.

Documentos de identificação, inscrições e dados bancários não são fontes técnicas para esta entrega e não devem entrar no Git. A pasta pessoal da IC e os PDFs dos autores permanecem fora do repositório; a revisão registra referências e análises próprias.

## Alinhamento com o projeto oficial

O objetivo geral oficial é desenvolver uma IHC para auxiliar no controle e acompanhamento de agentes autônomos. Os objetivos específicos incluem requisitos, tecnologias, sistema web, localização em tempo real, chatbot para consultas/comandos/suporte, segurança, testes simulados e avaliação real. A justificativa prevê inicialmente **um agente específico**, com expansão posterior.

O documento não obriga a inventar um algoritmo de SLAM, substituir LiDAR por VLM, treinar um modelo de linguagem ou começar com vários robôs simultâneos. LangGraph, RGB-D e grafos semânticos são escolhas de arquitetura que precisam servir ao objetivo de interação, e não produtos científicos automaticamente novos.

Pelo cronograma escrito, 16/10/2026 está na etapa de levantamento bibliográfico de 01/09 a 01/11/2026; o chatbot é previsto para junho–setembro de 2027. O protótipo técnico antecipa atividades, mas isso não elimina a necessidade de requisitos e avaliação. Há datas finais inválidas, `31/09/2027`, que devem ser conferidas com a orientação na documentação acadêmica; não foram alteradas nas fontes pessoais.

| Objetivo da IC | Base existente | Próxima evidência necessária |
| --- | --- | --- |
| Interface web e interação remota | Login, seleção, operação e perfis por tópicos | Tarefas observadas com usuários e condições de conexão explicitadas |
| Localização em tempo real | Adaptadores ROS, mapa observado, pose e câmeras | Medir erro, atualização, perda de localização e reconexão |
| Chatbot de consultas e comandos | Fontes e grafos preservados; atuação por IA desativada | Ferramentas limitadas e respostas fundamentadas em estado/evidências |
| Segurança | Ponte de atuação e testes de veto/expiração/cancelamento | Ensaios integrados documentados; não extrapolar testes unitários para segurança física certificada |
| Flexibilidade para outros agentes | Cadastro de perfis e escolha de tópicos | Validar um segundo perfil/plataforma; isso é distinto de coordenação simultânea |
| Usabilidade/confiabilidade | Fluxos implementados, testes de contrato e registros anteriores | Estudo comparativo com métricas pré-definidas, cenários e análise de falhas |

## Como o programa se encaixa

```mermaid
flowchart TD
  Pessoa[Usuário] --> App[React: App e sessão]
  App --> Login[Intro: login original]
  App --> Selecao[RobotSelection: iframe do HTML aprovado]
  Selecao --> Cena[Three.js: panorama, plataformas, modelo e reflexo]
  Selecao --> Cadastro[RobotRegistry: perfis e tópicos]
  Cadastro --> API[FastAPI: sessão e persistência]
  Selecao --> Operacao[Dashboard: câmeras, mapa e controles]
  Operacao --> ROS[ROS2Service: gateway ou ROSBridge]
  ROS --> Nav[Nav2: planejamento e execução]
  ROS --> Seg[Ponte de segurança independente]
  Nav --> Seg
  Seg --> Rob[Robô simulado ou plataforma configurada]
  Rob --> Sens[Imagens, LiDAR, odometria e TF]
  Sens --> SLAM[SLAM: mapa e localização]
  Sens --> Operacao
  SLAM --> Operacao
  Sens -. pesquisa preservada .-> Mem[Percepção e memória espacial]
  Mem -. futura operação habilitada .-> LLM[LLM e LangGraph]
  LLM -. metas validadas .-> Nav
```

O menu 3D apresenta as plataformas e ajuda a escolher o robô. Seu panorama é uma fotografia do laboratório; não é um mapa reconstruído pelos sensores. Na operação, o mapa é outra representação: a grade de ocupação e as observações do robô. Essas duas telas têm funções distintas.

`App.tsx` decide entre login, seleção e operação. `RobotSelection.tsx` mantém sessão/API no React e hospeda o HTML fornecido pelo usuário. O script `prototype.js` desenha a cena; `integration.js` conecta o formulário e os perfis por mensagens com origem/janela verificadas. `backend/robots.py` armazena perfis e modelos enviados em diretório local de dados, fora do Git. Cada perfil informa transporte, tópicos, câmeras e referenciais. Adicionar um perfil suportado evita editar componentes da interface; não implementa automaticamente um novo driver ou protocolo robótico.

`ROS2Service.ts` adapta gateway HTTP/WebSocket ou ROSBridge. A câmera principal e a secundária usam tópicos do perfil. `Map.tsx` converte o clique para coordenadas usando resolução/origem da grade; no perfil gateway, o destino segue para a integração Nav2. `TeleopService.tsx` cuida da interação manual. A segurança da NARA local fica em processo próprio, com veto independente do tempo de resposta do modelo. Outros perfis ROSBridge precisam de proteção equivalente na plataforma; o formulário não a instala sozinho.

A entrada integrada é `backend/app.py`, que inicializa o adaptador rclpy e o FastAPI. `backend/main.py` permanece como compatibilidade. O sistema ainda importa/constrói módulos cognitivos quando `NARA_AI_ENABLED=0`; por isso remover seus arquivos do commit quebraria a inicialização. A flag desativa as atuações correspondentes, não significa que toda essa árvore de dependências deixou de existir.

Há mais de um grafo LangGraph nas fontes. O grafo de missões, o fluxo de percepção e a referência espacial têm escopos e chamadas diferentes. Um desenho de nós não prova que todos sejam executados pela tela atual. A explicação detalhada identifica os `invoke` reais, os gates e os módulos legados em [CODIGO.md](CODIGO.md).

## O papel útil de LLM, VLM, detector e SLAM

Um LLM processa linguagem e pode selecionar ferramentas, resolver ambiguidades e produzir respostas. Um VLM processa informação visual e linguística: por exemplo, associa uma imagem a descrições, atributos ou regiões. Existem arquiteturas e formas de treinamento diferentes; entender uma imagem não implica conhecer sua escala, pose no prédio ou transitabilidade para uma cadeira.

SLAM estima a trajetória e a estrutura espacial com os sensores. A odometria de rodas é uma das fontes e acumula deriva; o sistema de localização/SLAM e a árvore TF fornecem referências corrigidas. Nav2 usa mapa, pose, costmaps e controladores para executar uma meta, inclusive com SLAM online: não exige em todos os casos um mapa pronto anterior.

Para localizar um objeto, a detecção/segmentação delimita pixels, a profundidade RGB-D fornece medidas e a transformação de câmera para `map` no instante da captura fornece a posição. A associação multivista decide quais observações pertencem à mesma instância. VLM e características visuais acrescentam semântica; o texto não substitui essa associação. OpenCV é uma biblioteca, não um detector de qualquer objeto por si só.

Uma porta observada é uma hipótese de passagem. Só a travessia geométrica confirmada deve fechar uma visita e abrir outra. Entrada e saída são papéis relativos à visita, não necessariamente duas portas físicas diferentes. Começar com esse caso é razoável, mantendo passagens abertas como extensão. A localização e a aparência ajudam a reutilizar o ID ao voltar ao corredor; um nome gerado novamente não deve criar outro corredor automaticamente.

O detector atual é YOLOX, com pesos externos. Um objeto CAD pode ou não ser reconhecido por um detector pré-treinado: dependerá da classe e da diferença visual. Não é correto concluir que nenhum objeto simulado será reconhecido. Primeiro medir um baseline; depois decidir entre ajuste supervisionado e detecção de vocabulário aberto. Treinar para decorar um único layout não demonstra generalização.

Guardar vinte legendas também não garante conhecimento melhor: vinte imagens quase iguais ou vinte alucinações podem repetir o mesmo erro. Selecionar vistas independentes, guardar a pose da captura e manter proveniência é mais importante que uma contagem fixa. Em salas adjacentes, proximidade euclidiana sozinha pode fundir observações separadas por parede.

## Aplicação recomendada: missões conversacionais com evidências

Começar com quatro capacidades que compartilham o mesmo mapa e histórico:

1. **Consultar:** “Onde estamos?”, “Quais lugares já foram observados?” e “O que você sabe desta sala?”. Recuperar dados e imagens, distinguindo medida, hipótese e informação desconhecida.
2. **Resolver uma referência:** “Vá para o corredor perto da mesa de exposição”. Interpretar lugar, objeto e relação; recuperar entidades existentes; esclarecer apenas ambiguidades relevantes.
3. **Executar e acompanhar:** escolher uma pose livre de aproximação e despachar uma missão validada. O LLM seleciona o que fazer; a pilha robótica executa e pode vetar.
4. **Explicar uma falha:** “Por que parou?”. Usar um evento com motivo, distância solicitada/percorrida, distância medida ao obstáculo, setor e timestamps. Sem evidência visual atual, dizer “obstáculo”, sem inventar que seja parede ou pessoa.

Exemplo de contrato desejado, **não de funcionalidade já ativada**:

```json
{
  "tool": "navigate_to_landmark",
  "place_id": "place-02",
  "landmark_id": "object-17",
  "relation": "near",
  "evidence_ids": ["observation-31", "observation-46"]
}
```

Esses IDs são ilustrativos. Na execução, precisam existir na memória, pertencer ao mapa/robô corretos e ter evidências válidas. O código resolve a pose e verifica o destino antes de chamar Nav2. Uma ferramenta de movimento relativo recebe distância tipada e executa medição/segurança fora do LLM. Parada e cancelamento não esperam a inferência terminar.

Essa aplicação cria uma dependência funcional da percepção: sem a memória espacial, a referência descritiva não pode ser resolvida; sem o supervisor, falta a interpretação de intenção e a mediação das ambiguidades. Isso oferece uma contribuição mais fácil de avaliar que um chatbot paralelo à operação.

## O que a literatura acrescenta

- **ConceptGraphs e HOV-SG:** referências para objetos persistentes, evidências e hierarquia espacial. Contribuem com representação; não substituem localização nem comprovam a qualidade do diálogo da NARA.
- **VLMaps:** referência para consultas por linguagem sobre representações espaciais.
- **VLFM e OpenFrontier:** referências para priorizar onde explorar quando o alvo ainda não foi observado. Uma fronteira promissora continua sendo hipótese, não prova de objeto existente.
- **SayCan e SayPlan:** referências para conectar linguagem a habilidades ou entidades verificáveis e usar feedback de execução. Não autorizam o modelo a inventar capacidades físicas.
- **CoIN e QAsk-Nav:** referências próximas ao foco de IHC: quando perguntar para desambiguar o alvo, e como separar o ganho da interação do ganho da navegação.
- **SwarmChat:** referência de modalidades e decomposição de contexto, intenção e planejamento; sua avaliação preliminar não prova que qualquer sistema com vários módulos já coordene uma frota.

Fontes e limites por trabalho estão em [PESQUISA-VLM.md](PESQUISA-VLM.md). Fontes conversacionais complementares: [SayCan](https://say-can.github.io/), [SwarmChat](https://arxiv.org/abs/2509.16920) e [revisão de HMI em telerrobótica de Abdullah et al.](https://arxiv.org/abs/2412.01753). Esta última reforça o vínculo entre autonomia, feedback ao operador e comunicação, mas não demonstra os resultados desta cadeira.

Os surveys de Downloads servem para fundamentos e organização da bibliografia. Não são experimentos de navegação da NARA e não devem ser usados como prova de desempenho ou segurança da implementação. Um fichamento gerado por IA também não verifica o que o código realmente faz: afirmações como “latência zero” ou “elimina falhas” precisam ser substituídas por medidas e limites.

## Escolha de modelos e custo local

Foram verificados nesta máquina RX 9060 XT, cerca de 15,92 GiB de VRAM e 15,27 GiB de RAM total. Os modelos locais incluem `qwen3.5:2b`, `qwen3-vl:2b` e `qwen2.5:3b`, além dos modelos anteriores. Não foi executada inferência nem benchmark nesta revisão.

Comparar primeiro os dois VLMs 2B já instalados, com as quantizações efetivamente disponíveis. Manter `qwen2.5:3b` como baseline textual e o detector como baseline visual. Isso compara configurações implantáveis; não isola arquitetura se as quantizações diferem. Registrar hash, quantização, template, backend, resolução/crops, limite de saída e modo de raciocínio.

O melhor modelo para o projeto será o que resolver as tarefas necessárias com qualidade, custo e latência aceitáveis **enquanto Gazebo/SLAM/UI também executam**, não o que tiver a maior pontuação genérica. Medir chamadas frias e quentes, p50/p95, RAM/VRAM, backlog e impacto nas frequências dos outros componentes. Descartar frames redundantes e acionar o VLM por novidade/ambiguidade é uma hipótese de eficiência a comparar com chamadas periódicas.

## Plano incremental com critérios de aceite

| Fase | Entrega | Critério verificável |
| --- | --- | --- |
| Marco atual | HMI panorâmica e integração preservadas em commit local | Build, testes, fontes necessárias incluídas, dados locais fora do Git; IA continua desligada |
| 1 — observabilidade | Contratos de missão/evento e consultas determinísticas | IDs, timestamps, mapa/robô e origem das medidas chegam ao diálogo; parada funciona durante inferência lenta simulada |
| 2 — memória mínima | Corredor, uma sala e passagem; RGB-D e histórico por visita | Ida/volta preserva identidades; inferência atrasada vai à captura correta; medidas de duplicata/fusão e erro de posição |
| 3 — resolução semântica | Texto → IDs observados → pose livre → Nav2 | Alvo único é resolvido; ambiguidade pede esclarecimento; alvo ausente não produz coordenada fictícia |
| 4 — comparação científica | Mesmos cenários com e sem memória/VLM/diálogo | Métricas primárias e falhas comparadas, com orçamento computacional fixo |
| 5 — extensão | Novas passagens, segundo perfil/robô e validação física planejada | Reconfiguração e testes próprios; sem prometer transferência real apenas trocando tópicos |

Para uma primeira pesquisa controlável, fixar navegação, sensores e mapa nos ensaios de diálogo. Usar replays para investigar associação e atraso antes de missões online. A exploração desconhecida pode ser um experimento separado; misturá-la imediatamente com reconhecimento, diálogo e coordenação de frota impede identificar a origem das falhas.

Comparações prioritárias: **interface direta**, **linguagem com mapa nomeado sem VLM** e **linguagem com memória visual fundamentada**. A segunda condição importa: sem ela, um ganho de conveniência do comando textual pode ser atribuído indevidamente ao VLM. Para questionamento, comparar nunca/sempre/seletivo; para percepção, comparar uma vista/múltiplas e periodicidade/evento. O protocolo detalhado da pesquisa acrescenta os baselines geométricos necessários.

Métricas primárias sugeridas: sucesso no destino/instância corretos e esforço do usuário. Secundárias: tempo, distância, intervenções, perguntas desnecessárias/ausentes, duplicatas/trocas de ID, erro espacial, alucinações verificáveis, recuperação e latência p95. Usabilidade e carga de trabalho devem usar instrumentos definidos antes da coleta, por exemplo NASA-TLX, sem tratar número de participantes arbitrário como garantia estatística. [Material oficial NASA-TLX](https://humansystems.arc.nasa.gov/groups/tlx/downloads/TLX.pdf).

## Limites e pendências do código

A auditoria identificou pontos que precisam de correção ou teste antes de retomar IA/publicação online:

- Autorização não uniforme em endpoints de comando, navegação e WebSocket; login da tela não equivale a proteção de toda a API.
- O transporte gateway não encaminha atualmente BatteryState ao componente da bateria.
- Uma recusa de `MappingService.observe` pode devolver `detail`, enquanto a rota espera `reason`; pode resultar em HTTP 500 em vez de recusa legível.
- Há rotas/visualizadores preservados que não são montados pelo roteamento React atual; um botão antigo ou endereço não comprova visualizador ativo.
- Cadastro via interface cria perfis; atualização já existe na API, mas não há fluxo completo de edição equivalente na cena.
- Portabilidade de configurações e consistência de referenciais continuam relevantes na troca simulado/real. Navegação e cobertura completas não foram ensaiadas nesta revisão.

Esses limites estão descritos por arquivo e linha em [CODIGO.md](CODIGO.md). Foram preservados como diagnóstico, sem ativar a IA ou reescrever a interface durante a revisão.

## Verificações e registro do marco

O build TypeScript/Vite passou. Foram aprovados quatro testes da API de sessão/perfis e 104 testes de lógica existentes, executados em contêiner descartável, somente leitura e sem rede. Eles usam cenários e dependências controladas: não constituem teste integrado de todas as missões, comparação de VLM ou ensaio físico. As evidências de navegador anteriores continuam sendo históricas; não foram apresentadas como nova navegação validada nesta data.

Na preparação do primeiro commit, retirar do versionamento dados persistentes, segredos, mapas/bancos locais, capturas e resultados de sessão, dependências instaladas, pesos ONNX e relatórios gerados. Preservar as fontes, ferramentas de geração, dependências locais distribuídas e os assets de que o pacote depende. O estado e as exclusões estão em [COMMIT-AUDITORIA.md](COMMIT-AUDITORIA.md).

A cópia distribuída da fotografia mantém resolução e pixels, com remoção de metadados de localização e sem reencodificar o JPEG. O original em Downloads é mantido intacto. As ferramentas de navegador passam a usar Playwright declarado no próprio projeto, em vez de uma instalação pertencente a outro repositório. Essas correções preparam o marco para revisão; não são novos resultados de percepção ou navegação.

O relatório registra o ponto de partida e a direção de pesquisa. O identificador do commit efetivamente criado é informado na entrega, evitando inserir o próprio hash dentro do arquivo que o define. Não é feita publicação no GitHub nesta etapa.
