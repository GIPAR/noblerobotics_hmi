# Seleção de robôs e operação da HMI

Esta etapa recupera a organização da HMI GIPAR: câmera principal em destaque,
câmera secundária e mapa observado à direita. O login conserva sua apresentação.
Após autenticar, o operador escolhe um robô no carrossel 3D do novo HTML aprovado,
com o panorama GIPAR fornecido pelo usuário. O administrador abre o cadastro pela
plataforma “+” dentro da cena. Não há menus superiores de cadastro ou documentação.
A composição, os aros laranja, a câmera de FOV vertical 30°, a iluminação de estúdio,
o refletor translúcido e o carrossel circular vêm do HTML de 07/10/2026.
O alfa do reflexo foi aumentado de 0,26 para 0,50 para tornar a NARA visível no piso.
O panorama desliza conforme a posição do carrossel, com os mesmos filtros e
tratamento de piso do original. A NARA mantém o modelo e as cores de seu URDF.
O iframe recebe foco ao carregar e ao retornar de outra aba, sem exigir clique
na cena. Setas e A/D (inclusive maiúsculas) navegam; Enter ativa a plataforma.
Campos do cadastro mantêm seus próprios atalhos e digitação, Escape fecha o
formulário e restaura o foco. O teclado continua disponível ao voltar da operação.
A fotografia original é `IMG_5593.jpeg`, com 9.429.737 bytes e
16366 × 3736 pixels. A cópia distribuída `lab_panorama.jpg` tem 9.424.414 bytes:
em 16/10/2026 foram removidos apenas metadados privados EXIF/XMP/IPTC/comentários,
sem reencodificar nem alterar resolução, pixels, cores ou scans JPEG. O original
em Downloads permanece intacto; a proveniência separa hash da fonte e do asset.
A miniatura embutida no HTML, de 465 KB, foi substituída pelo original.
Trata-se de uma imagem plana ampla; não é um ambiente esférico 360°.
Quando há apenas a NARA e a plataforma “+”, a posição horizontal muda de
50% para 90% ao selecionar “+”; listas maiores conservam a fórmula do protótipo.

Alterações ficam em `AULO-LLM`. `origin/development` e `origin/main` foram
consultadas por `git show`, sem checkout, merge ou alteração dessas branches.
Referências usadas: development `7e17adf1737251bfd8d96f168f9b90d124d7f631`
e main `dc937f2aa14b75f1028224dc6e5612d87d791b97`.
Protótipo visual: `~/Downloads/Menu_de_seleção_3D.html`.

## Fluxo de execução

```mermaid
flowchart TD
    Intro[Intro.tsx: login original] --> App[App.tsx: sessão e rotas]
    Intro --> People[people.py: credenciais]
    People --> Auth[auth.py: cookie assinado e função do usuário]
    App --> Selection[RobotSelection.tsx: seleção e cadastro]
    Selection --> HTML[index.html: página original aprovada]
    HTML --> Scene[prototype.js: cena, plataformas e carrossel original]
    Scene --> Panorama[lab_panorama.jpg: IMG_5593.jpeg original de Downloads]
    HTML --> Integration[integration.js: formulário e ponte com React]
    Integration --> Selection
    Selection --> Registry[RobotRegistry.ts: API de perfis]
    Registry --> Robots[robots.py: cadastro persistente e autorização]
    Selection --> Store[Store.ts: perfil selecionado]
    Store --> ROS[ROS2Service.ts: transporte e tópicos]
    App --> Dashboard[Dashboard.tsx: câmeras e mapa]
    Dashboard --> Camera[SwitchCode.tsx: URLs de vídeo por tópico]
    Dashboard --> Map[Map.tsx: OccupancyGrid e clique para meta]
    Dashboard --> Teleop[TeleopService.tsx: WASD e joystick]
    Map --> ROS
    Teleop --> ROS
    ROS --> Gateway[Gateway NARA: HTTP e WebSocket]
    ROS --> Bridge[ROSBridge: publish, subscribe e rosapi]
    Camera --> Video[Gateway Image para MJPEG ou web_video_server]
    Gateway --> Node[nara_agent_node.py: executor rclpy]
    Node --> Safety[Controle local, Nav2 e veto por LiDAR]
    Safety --> GZ[ros_gz_bridge e Gazebo Harmonic]
    GZ --> Sensors[Image, LaserScan, Odometry e TF]
    Sensors --> SLAM[SLAM: mapa observado e localização]
    Sensors --> Video
    SLAM --> Map
```

## Linha do tempo de uma operação

1. **Entrar:** `people.py` valida a conta e emite cookie HttpOnly assinado.
   `GET /api/session` restaura a sessão. O papel de administrador é verificado
   no backend; mudar o estado visual no navegador não permite cadastrar.
2. **Selecionar:** `GET /api/robots` lê os perfis em `data/hmi/robots.json`.
   A NARA local é o perfil inicial quando ainda não há arquivo.
3. **Cadastrar:** o administrador seleciona a plataforma “+” e abre o
   formulário original do protótipo. Informa nome, identificador, namespace,
   modelo, referencial, transporte, endereços e tópicos. Arquivos vão para
   `data/hmi/models/`, nomeados por hash. GLB incorpora geometria e texturas;
   OBJ/STL são tratados como geometria. A tela também reaproveita os
   importadores URDF/GLTF/DAE do HTML: um robô e seus arquivos de apoio são
   convertidos em um GLB único antes do upload. Modelos CAD anônimos não são
   acrescentados à lista de robôs.
4. **Descobrir:** gateway usa `get_topic_names_and_types()` do nó ROS;
   ROSBridge consulta `/rosapi/topics` no endereço informado. Sugestões são
   filtradas por namespace e tipo de mensagem. Revisar não equivale a editar código.
5. **Conectar:** `Store.ts` configura `ROS2Service` antes de abrir a conexão.
   A troca encerra a conexão anterior e limpa assinaturas do perfil antigo.
6. **Observar:** a câmera principal e a secundária têm URLs distintas.
   O mapa vem de SLAM. Câmera secundária vazia produz um estado explícito,
   em vez de duplicar a principal. Na NARA simulada foram confirmados frames
   ROS reais da ZED (`camera_link/image`, 640×480) e da câmera voltada ao
   usuário (`camera_user`, 800×800). Isso não comprova a identidade de um
   tablet físico. Os nomes acompanham a troca de vistas, sem distorcer a
   imagem quadrada. Avisos de câmera são vinculados a perfil, URL e slot;
   são retirados quando essa fonte carrega ou muda, mantendo outros avisos.
   A montagem da ZED foi conferida no repositório de simulação original,
   `origin/development` commit `924fc5f166918d0a89cd6fa48887f9d86dc6c598`.
   Na cópia AULO-LLM, restaurou-se `camera_joint` para `x=-0,41 m`, altura 1,34 m
   e rotação original. A imagem volta a incluir parte da cadeira. A câmera
   voltada ao usuário conserva sua montagem original. Ver `camera-reference.md`.
7. **Comandar:** WASD/joystick usa `cmd_vel` do perfil; clique converte
   pixel em coordenadas usando resolução, origem e orientação do mapa.
   O mapa também aceita foco por Tab, seleção pelas setas e envio por Enter.
   No gateway a meta é enviada à ação Nav2; em ROSBridge é publicada no
   tópico `PoseStamped` configurado e requer um consumidor de metas no robô.
8. **Acompanhar:** sensores e resultados retornam ao transporte. O código
   local do robô continua responsável pela segurança e pela navegação.

## Leitura da bateria

A faixa usa um botão de detalhes, sem rolagem horizontal ou altura dependente
apenas de `vh`. “Sem conexão” indica transporte indisponível; “Sem dados” indica
que não há percentual válido recebido. A ausência de `BatteryState` no Gazebo
não se transforma em uma leitura falsa de 0%. Carga e tensão desconhecidas são
`null`; os valores válidos usam `%` e `V`. A leitura é limpa ao trocar perfil ou
reconectar. O teste usa mensagens `BatteryState` em uma ponte ROSBridge isolada.
O gateway NARA ainda não encaminha `BatteryState` à sua telemetria WebSocket;
essa entrega não acrescenta um sensor de bateria ao simulador.

## Contratos e limites dos transportes

| Função | Gateway NARA local | ROSBridge configurável |
|---|---|---|
| Movimento | `POST /api/motion`, epoch da autorização | `Twist` no tópico do perfil |
| Parar | `POST /api/explore/stop`, trava/cancelamento local | `Twist` zero no tópico do perfil |
| Liberar | `POST /api/control/resume` com dados recentes do LiDAR | Responsabilidade do controle local do robô |
| Meta | `POST /api/navigation/goal` → cliente Nav2 | `PoseStamped` no tópico de destino |
| Mapa | `/api/navigation` + `/api/navigation/map.png` | Assinatura de `nav_msgs/msg/OccupancyGrid` |
| Vídeo | `/api/robots/{id}/camera/main` ou `.../secondary` | `{video_url}/stream?topic=...&type=mjpeg` |
| Descoberta | `/api/ros/topics` → grafo ROS vivo | `/rosapi/topics` via WebSocket |

O gateway local atende um namespace de atuação. Um cadastro com outros tópicos
de movimento é rejeitado nesse transporte: use ROSBridge para outro robô.
A conexão ROSBridge não instala sensores, Nav2 ou parada de emergência no robô.
O perfil configura a HMI; a plataforma precisa oferecer os consumidores e
as salvaguardas correspondentes. Publicar zero não substitui cancelamento de
uma ação Nav2 em outro robô. Nesta entrega não foi validada uma segunda
plataforma física nem a navegação ROSBridge com pessoa embarcada.

## Mapa dos arquivos

A documentação é uma entrega separada da HMI: `arquitetura-interface.html`,
`arquitetura-interface.pdf` e `code-map.json`, nesta pasta. Não há link ou
rota de documentação na tela de seleção ou operação. A sequência, os blocos
de arquivos, as definições e as conexões estão no relatório. `code-map.json` é gerado
por `tools/build_code_map.py`, também executado antes de cada build frontend.
Imports Python são extraídos por AST; imports TS/CSS por sintaxe de importação.
Os contratos HTTP/ROS são declarados à parte. Não é um grafo de chamadas em
execução. Configurações e módulos de pesquisa preservados aparecem mesmo
quando não estão ativos nesta fase.

## IA e continuidade da pesquisa

`NARA_AI_ENABLED=0` é o padrão. Chat com atuação, exploração cognitiva e
inferência/síntese visual são bloqueados. Não se inicia uma missão LLM pela
tela de operação. Os módulos de pesquisa ficam preservados para retomada
posterior, depois da validação da HMI. Não foi implementado novo treinamento
YOLO, mapeamento VLM ou voz nesta etapa.

Ordem futura: contratos tipados de ferramentas → percepção assíncrona com
pose de captura → memória semântica → avaliação de modelos → STT/TTS e API.
Essa sequência não constitui uma afirmação de que esses módulos já funcionam.

## Execução e validação

```bash
npm run build --prefix frontend
bash nara-sim/tools/start_research_stack.sh
docker exec nara_hmi_gateway python3 /workspace/tools/test_robot_registry.py
node tools/verify_selection.cjs
DISPLAY=:1 node tools/verify_selection_visual.cjs
DISPLAY=:1 node tools/verify_selection_keyboard.cjs
```

Abrir `http://localhost:8000`. Contas locais existentes: `gipar` administrador,
`user` usuário comum; senha pelo ambiente `NARA_HMI_PASSWORD` ou configuração
local existente. Não há senha embutida no cadastro dos robôs.

O teste API usa diretório temporário; o teste visual intercepta somente
cadastros de demonstração e abre uma ponte isolada em `127.0.0.1:19090`.
Não grava robôs fictícios nem modelos de teste na lista do usuário. Verifica
o carrossel original, a plataforma “+”, importação URDF com malhas de apoio,
exportação GLB, erros de cadastro e autorização por papel. As duas câmeras NARA e o modelo CAD
foram carregados do gateway real. Troca de câmeras, restauração da ZED como
principal e remoção de erros antigos ao trocar de perfil também foram verificadas. Comandos ROSBridge e conversão de mapa
foram testados na ponte isolada. Não foi executado percurso físico nem
missão Nav2 como parte desses testes de seleção.

A correção do panorama tem uma verificação adicional com o único perfil NARA
realmente cadastrado, sem substituir a lista por robôs de teste. Esse teste
confirma que o HTTP entrega exatamente os bytes do asset distribuído e seus
hash/dimensões conferem com a proveniência, que o
refletor RGBA está ativo, que o fundo muda ao selecionar “+” e que iframe,
CSS e scripts estão versionados por conteúdo. As capturas de 1920 × 1080,
1870 × 940 e 390 × 844 estão em `.impeccable/review/full-panorama/`.
O teste foi executado com a GPU AMD da máquina, sem erros JavaScript ou WebGL.

A verificação de teclado usa entrada de teclado na página, sem clique prévio
no iframe. Cobre chegada, maiúsculas, atalhos de navegador, formulário,
retorno de outra aba, retorno da operação e recarga. A conexão da operação
é isolada no teste para não enviar comandos ao ROS; evidências ficam em
`.impeccable/review/keyboard/`.

## Acesso pela rede e hospedagem

`localhost:8000` acessa a aplicação no computador que a executa. A configuração
original descrita em `docs/development.md` e `docs/ap-manager/ap-manager.sh`
usa `noblegipar.duckdns.org` para chegar ao ponto de acesso local `192.168.4.1`.
Em 07/10/2026 a consulta DNS nesta máquina também retornou `192.168.4.1`;
isso não comprova hospedagem pública na internet. O navegador remoto precisa
ter acesso ao gateway e às fontes de imagem/telemetria, além da página.

Para uma publicação pela internet, a HMI e o gateway precisam ser acessíveis
por HTTPS/WSS, mantendo a execução de ROS/Gazebo no computador de simulação
ou em um servidor adequado. Servir apenas os arquivos do frontend não hospeda
o simulador. Um proxy com domínio e controle de acesso pode manter a interface,
API e WebSocket na mesma origem. Endpoints de controle do gateway atual ainda
precisam de autorização de servidor antes de uma exposição pública; o login
da interface não cobre todos esses endpoints. Nenhum domínio, túnel ou servidor
externo foi configurado nesta correção. Um destino existente precisa ser
confirmado antes de preparar a publicação isolada da AULO-LLM.

Referência de compatibilidade HTTPS/HTTP:
https://developer.mozilla.org/en-US/docs/Web/Security/Defenses/Mixed_content

## Proveniência e isolamento do protótipo

`frontend/public/assets/selection/index.html` é a página aprovada incorporada,
com seus estilos e script de cena separados em `prototype.css` e `prototype.js`.
`tools/import_selection_prototype.py` reproduz a importação; `SOURCE.md` registra
os hashes do HTML e do JPEG de Downloads, mantidos intactos. O JPEG original
tem SHA-256 `7c3b3d2d8b416bee184ffc0381447bed3a9a4c819651ddc2ecdf3bd0d662f4b6`.
O asset sem metadados privados tem SHA-256
`7923ee0673dd4bbce8bc0d88beb06f67f752202ed8d710901df0aa0719e06f70`.
`tools/panorama_asset.py` preserva os segmentos de imagem e remove os campos
privados durante futuras importações; `tools/test_panorama_asset.py` verifica
esse contrato sem exigir os arquivos de Downloads.
`tools/build_selection_revision.py` calcula uma revisão a partir dos arquivos
da cena antes do build; React, iframe, scripts e CSS usam essa revisão nas URLs.
O panorama também usa seu hash na URL para evitar a reutilização da miniatura
em cache. O build usa somente os arquivos já incorporados no repositório.
As bibliotecas Three.js e a fonte
Rajdhani do protótipo são locais e conservam suas licenças. Os modelos de
demonstração do arquivo original não são incluídos no produto.

A página roda em um iframe da mesma origem. `RobotSelection.tsx` verifica
origem, janela emissora e canal de cada mensagem, aplica o papel do usuário e
chama os serviços já existentes. O backend continua sendo a autoridade da
sessão e do cadastro. O iframe não recebe a senha. O clique/Enter no robô
central seleciona seu perfil; as plataformas laterais continuam sendo navegação
do carrossel. O login e os comandos da operação foram preservados. A correção
mais recente limita-se ao JPEG original, à visibilidade do reflexo, ao panorama
com duas plataformas e à atualização dos arquivos em cache.
