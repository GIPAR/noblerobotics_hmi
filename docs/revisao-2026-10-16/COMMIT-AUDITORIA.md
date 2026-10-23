# Auditoria do primeiro commit AULO-LLM — 16/10/2026

A primeira fase foi uma auditoria somente de leitura, a partir de `dc937f2`.
Depois foi autorizada a correção de privacidade do JPEG distribuído, da ferramenta
de importação, da proveniência e dos registros canônicos correspondentes. Não
foram executados stage, commit, push, checkout, rede, build/versionamento de
assets, inicialização de serviço ou contêiner por este trabalho. O commit
proposto é local e registra uma baseline funcional da HMI panorâmica e dos
serviços que ela já exige.

## Resultado e condição do commit

A baseline é maior que a troca de um fundo: há 23 arquivos rastreados modificados,
fontes novas de sessão/perfis/gateway, adaptadores ROS, simulação e uma seleção
Three.js incorporada. A aplicação atual não funciona num checkout que contenha
somente os diffs dos arquivos já rastreados. É necessário incluir as dependências
novas indicadas abaixo.

Foi encontrado EXIF com tag GPS na fotografia distribuída
`frontend/public/assets/selection/lab_panorama.jpg`. Os valores privados não
foram divulgados. A correção de 16/10/2026 removeu apenas o segmento APP1 da
cópia distribuída: 5.323 bytes de metadados. O JPEG passou de 9.429.737 para
9.424.414 bytes, mantendo exatamente os pixels decodificados, os scans
codificados, quantização, cores, ICC e resolução. A versão final não contém
APP1/EXIF/XMP, APP13/IPTC nem COM; a origem em Downloads permanece intocada.
Hashes, proveniência, URL CSS, importador e teste visual foram atualizados.
Esse achado de privacidade está corrigido na cópia candidata.

Não foram detectados tokens de provedor, chaves privadas nem URLs com credenciais
nos arquivos candidatos por busca de padrões. A segunda passagem focada em
assinaturas fortes de chaves/URLs autenticadas cobriu 199 arquivos fonte/config
sem encontrar ocorrências. Isso é uma inspeção estática e
não uma certificação de ausência absoluta. A chave de sessão local existente em
`data/hmi/.session-key` está corretamente ignorada. Não ler nem versionar.

## Manifesto recomendado: incluir

Manter os arquivos já rastreados do repositório e registrar as 23 modificações
atuais. Os grupos novos seguintes formam a baseline coerente:

| Caminho/grupo | Motivo e cuidado |
| --- | --- |
| `.gitignore`, `.dockerignore` | Exclusões de dados/ambientes e contexto Docker. Completar as exclusões abaixo antes de qualquer `git add` amplo. |
| `README.md` | Entrada da aplicação; links para relatórios excluídos precisam ser tratados como artefatos geráveis. |
| `frontend/package.json`, `frontend/package-lock.json`, `frontend/vite.config.ts` | Dependências e build reproduzível por lockfile. |
| `frontend/src/**` | HMI, seleção, telemetria, serviço ROS e fontes de pesquisa preservadas. Inclui `RobotSelection`, `GatewayAPI`, `RobotRegistry`, `selectionRevision.ts`, `Research`, `SceneView`, `RobotModel` e `ArchitecturePage`; os últimos não são todos rotas atuais, mas são código fonte, não evidência de sessão. |
| `frontend/public/assets/selection/index.html`, `prototype.css`, `prototype.js`, `integration.css`, `integration.js` | Página, cena, reflexo, carrossel e integração de cadastro/sessão. |
| `frontend/public/assets/selection/lab_panorama.jpg` | Fotografia distribuída com EXIF/GPS removido em 16/10/2026 e pixels preservados. Não incluir o original de Downloads. |
| `frontend/public/assets/selection/SOURCE.md`, `lab_panorama.jpg.json` | Proveniência e hash atualizados; preferir nome da fonte a caminho absoluto de usuário. |
| `frontend/public/assets/selection/vendor/**` | Dependências locais do protótipo, incluindo `LICENSE` MIT e `Rajdhani-OFL.txt` SIL OFL. São dependências distribuídas necessárias, não cache de npm. |
| `backend/__init__.py`, `app.py`, `main.py`, `auth.py`, `people.py`, `robots.py`, `backend/agent/*.py` | Entradas, sessão, cadastro, reconhecimento opcional e importações cognitivas existentes. Preservar também os módulos/haarcascade já rastreados. |
| `core/README.md`, `core/safety_bridge.py` | Processo independente de segurança usado por `run_unified.sh`. |
| `run_unified.sh` | Entrada efetiva de gateway e segurança, referenciada pela documentação e inicializador. |
| `nara-sim/config/dds_udp.xml`, `nara-sim/docker/Dockerfile`, `Dockerfile.unified`, `nara-sim/run_sim.sh` | Infraestrutura de execução ROS e imagens base/unificada. |
| `nara-sim/src/smartwheelchair/**` | Pacote colcon: CMake/package/setup, launch/config, scripts `nara_*`, assets `research_assets`, URDF, malhas, mundos e materiais. Ver a alternativa de reduzir assets legados abaixo. |
| `nara-sim/models/README.md` | Instrução de instalação dos pesos externos. Nenhum `.onnx` deve entrar. |
| `nara-sim/tests/*.py` | Testes fonte dos módulos que ficam na baseline; nenhum resultado/cache. |
| `nara-sim/tools/*` | Scripts fonte de geração/inspeção/benchmark/validação e `start_research_stack.sh`, `download_detector.sh`. Resultados produzidos por eles ficam fora. Scripts com caminhos de desenvolvimento fixos são dívida de portabilidade, não credenciais. |
| `tools/build_selection_revision.py`, `tools/build_code_map.py` | Obrigatórios: `npm run build` chama os dois em `prebuild`. Nunca excluir todo `tools/`. |
| `tools/import_selection_prototype.py`, `tools/panorama_asset.py`, `tools/test_panorama_asset.py` | Importação e limpeza reproduzível de metadados com biblioteca padrão, mais testes de regressão. A importação usa arquivos externos, mas não é executada pelo build. |
| `tools/test_robot_registry.py`, `tools/verify_selection*.cjs`, `tools/render_interface_report.cjs` | Testes e gerador fonte; execução/saídas devem permanecer separadas. Alguns usam caminhos Playwright de desenvolvimento. |
| `docs/interface/README.md`, `docs/interface/camera-reference.md` | Documentação fonte da HMI e da referência de montagem. |
| `docs/unified/*.md` | Arquitetura, execução, limites/validação e histórico fonte, preservando o estado da pesquisa sem seus registros brutos. |
| `docs/revisao-2026-10-16/*.md` | Revisão humana do commit, desde que não contenha segredos nem dumps privados. |

`DESIGN.md` e `PRODUCT.md` são documentação autoral opcional: podem entrar se o
responsável desejar registrar as decisões do produto. Não são dependências de
build/runtime. `CLAUDE.md`, `docs/agent/**` e configurações de agentes não fazem
parte desta baseline de produto.

### Por que a IA preservada ainda entra

`backend/app.py` importa `nara_agent_node`. Esse módulo importa
`backend.agent.state` na linha 67 e `backend.agent.graph` na linha 462;
`main()` instancia `NaraAgentSystem` na linha 488, mesmo com
`NARA_AI_ENABLED=0`. O grafo importa exploração/mapeamento, que por sua vez
importam geometria de lugares, memória semântica, recuperação, armazenamento,
detector e módulos de navegação/segurança. A flag bloqueia atuação cognitiva
pelos endpoints, mas não torna suas importações opcionais.

Excluir `backend/agent/` ou os scripts cognitivos por serem fase futura quebra o
gateway já na importação/inicialização. A separação exigiria refatoração e
validação próprias. Para este primeiro commit, preservar essas fontes é o
fechamento mais seguro e fiel ao estado atual. A imagem base declara LangGraph,
LangChain/Ollama e demais bibliotecas necessárias.

O servidor monta `research_assets/` e `meshes/` no import; também lê os URDFs
para entregar o modelo NARA. Esses assets não podem ser omitidos porque a tela
atual é panorâmica. O build usa apenas os arquivos incorporados; não precisa do
HTML/foto originais de Downloads.

### Assets legados de simulação e alternativa de tamanho

`sim_all.launch.py` inicia `nara_research.world`, cujos recursos externos locais
são as cinco texturas pequenas de `materials/textures/`. O mundo atual não usa
os três grandes modelos legados `iscas_museum`, `person_standing` e
`person_walking`. Porém `CMakeLists.txt` instala os diretórios `maps` e `models`
incondicionalmente e os outros launch/worlds preservados ainda os referenciam.

Para preservar todo o pacote ROS sem uma alteração de escopo neste commit,
incluir `nara-sim/src/smartwheelchair/models/**` e `maps/**` é coerente, embora
adicione assets históricos grandes. Para uma baseline estritamente limitada ao
mundo atual, excluir esses assets só após ajustar o pacote e documentar/remover
as referências dos cenários legados. Simplesmente deixar `models/` ausente pode
quebrar `colcon build` durante a instalação. Não criar arquivos sentinela ou
assets vazios que escondam a perda dos mundos históricos.

## Manifesto de exclusão explícito

Adicionar regras adequadas em `.gitignore` antes do stage (esta auditoria não o
modificou). Arquivos existentes continuam no disco; apenas ficam fora do commit.

- `/-l`: arquivo acidental/sem relação com a aplicação.
- `/.claude/`, `/CLAUDE.md`, `/.mcp.json`, `/.mcp.example.json`,
  `/.code-review-graph/`, `/.code-review-graphignore`, `/graphify-out/`,
  `/.graphifyignore`, `/docs/agent/`: ferramentas e configuração de agentes.
- `/.impeccable/`: capturas fornecidas pelo usuário, referências visuais,
  resultados locais de revisão e configuração do agente de design.
- `/.vscode/`: preferências da máquina.
- `**/node_modules/`, `/frontend/dist/`, `**/__pycache__/`, `*.pyc`,
  `**/.pytest_cache/`, `**/.mypy_cache/`, `**/.ruff_cache/`,
  `**/.venv/`, `**/venv/`, `**/env/`: dependências instaladas, build e caches.
- `/.env`, `**/.env`, `/backend/credenciais.env`, arquivos de segredos locais,
  preservando o exemplo já rastreado `frontend/.env.example` sem valores reais.
- `/data/hmi/`: chave de sessão, perfis persistidos e modelos enviados por usuários.
- `/nara-sim/build/`, `/nara-sim/install/`, `/nara-sim/log/`,
  `/nara-sim/evidence/`: saídas colcon, logs, mapas/bancos locais e evidências.
- `/nara-sim/models/*.onnx`: pesos externos, instalados por script com checksum.
- `/docs/unified/evidence/`: JSONs de sessão, resultados de testes e capturas.
- `/NOBLENARA_ARQUITETURA_E_CODIGO_COMPLETO.html`,
  `/NOBLENARA_ARQUITETURA_E_CODIGO_COMPLETO.pdf`, `/build_dossier.py`:
  dossiê gerado e gerador ad hoc dependente de caminhos pessoais da máquina.
- `/docs/interface/arquitetura-interface.html`,
  `/docs/interface/arquitetura-interface.pdf`, `/docs/interface/code-map.json`,
  `/docs/unified/REPORT.html`, `/docs/unified/NARA-Arquitetura-Unificada.pdf`:
  relatórios/índices derivados, reconstituíveis a partir das fontes. O `code-map`
  é refeito por `prebuild`; não é importado pela aplicação atual.
- `/docs/arquitetura_sugerida_nara.pdf`: documento binário de referência anterior,
  dispensável à baseline executável; pode ser entregue separadamente se desejado.
- Qualquer novo screenshot, gravação, dataset RGB-D, dump MongoDB, arquivo de
  mapa/banco de sessão ou resultado de benchmark: dados, não código fonte.

Não usar exclusão global `*.html`, `*.jpg`, `*.png`, `*.json`, `models/`, `tools/`
ou `vendor/` no Git: eliminaria assets ou fontes necessárias. A regra Docker
atual `*.html` não serve como modelo de gitignore: a imagem é baseada em mount do
workspace, não em cópia de toda a HMI para a imagem.

## Tamanhos observados antes da correção do JPEG

Tamanhos lógicos de arquivos; arredondamentos do `du` não são tamanho do commit.
Git comprime/deduplica blobs; o total abaixo não prevê exatamente seu pack.

| Grupo | Arquivos | Bytes |
| --- | ---: | ---: |
| Candidatos visíveis (`git ls-files -co --exclude-standard`) | 393 | 147.283.411 |
| Seleção incorporada completa | 20 | 11.095.630 |
| Fotografia panorâmica original distribuída | 1 | 9.429.737 |
| Malhas CAD da NARA | 8 | 1.468.294 |
| Modelos legados completos | 35 | 73.454.314 |
| `models/iscas_museum` | 7 | 15.269.672 |
| `models/person_standing` | 14 | 29.107.629 |
| `models/person_walking` | 14 | 29.077.013 |
| Mapas ROS estáticos | 6 | 1.553.204 |
| Texturas do mundo atual | 5 | 60.988 |
| Scripts ROS/Python e assets de pesquisa | 24 | 374.635 |
| Testes Python ROS | 15 | 65.645 |
| Ferramentas ROS | 41 | 193.218 |
| Capturas/revisões `.impeccable/review` a excluir | 38 | 17.389.099 |
| Evidências `docs/unified/evidence` a excluir | 28 | 4.951.453 |
| Dossiê geral PDF a excluir | 1 | 14.712.100 |
| Relatório PDF de interface a excluir | 1 | 3.534.931 |

O workspace inteiro tem cerca de 1,6 GB. O maior grupo, `nara-sim/evidence/`
(~1,4 GB), e os pesos ONNX (~35 MB) já estavam ignorados. Não há arquivo
individual visível acima de 100 MB. As duas grandes fotografias de introdução
(~6,67 MB e ~6,02 MB) já pertencem ao histórico; não são arquivos novos.

## Riscos reais e limites

1. **Privacidade no JPEG corrigida:** a cópia final foi verificada sem campos
   privados e com dados de imagem/pixels idênticos. O importador repete a limpeza
   para evitar reinserir EXIF/GPS. Nunca incluir a chave de sessão, dados faciais
   MongoDB, perfis ou imagens de usuário nas evidências.
2. **Configuração de autenticação:** `backend/people.py:62` contém fallback de
   senha de desenvolvimento; `tools/test_robot_registry.py` o reproduz no teste.
   Não é token de produção detectado. O gateway possui endpoints de controle
   ainda sem autorização uniforme, fato já documentado. Isso não impede um
   commit local; não apresentar a baseline como pronta para exposição pública.
3. **Checkout completo:** `tools/build_selection_revision.py`,
   `tools/build_code_map.py`, `backend/agent/`, módulos ROS transitivos, URDFs,
   malhas e diretórios montados precisam entrar juntos. Excluir todos os
   untracked produziria um checkout inexequível.
4. **Licenças declaradas:** raiz contém GPLv3; Three.js incorporado conserva
   MIT e Rajdhani conserva SIL OFL. `nara-sim/src/smartwheelchair/package.xml:8`
   ainda tem declaração de licença TODO e não foram encontradas licenças
   específicas dos assets históricos de museu/pessoas. Registrar proveniência
   antes de redistribuir publicamente esses assets; não presumir que um TODO
   substitua permissão. Isso é uma lacuna documental observada, não uma análise
   jurídica nem impedimento técnico ao commit local.
5. **Portabilidade:** `worlds/museum_finder.world:140` referencia caminho absoluto
   de outra máquina; esse cenário legado não é o padrão atual. Há caminhos de
   desenvolvimento em scripts de captura/Playwright e documentos. Padronizar
   ferramentas de validação quando forem usadas fora desta máquina.
6. **Reprodutibilidade parcial:** o frontend tem lockfile; dependências pip e
   imagens ROS não estão fixadas por digest/lock. A baseline registra a fonte,
   não promete reconstrução binária idêntica em qualquer data.
7. **Documentação de artefatos:** README/docs atuais têm links para PDFs/HTML
   gerados. Ao excluí-los, explicar como gerá-los ou ajustar links; não deixar
   o primeiro checkout anunciar arquivos inexistentes como fontes obrigatórias.

## Verificações antes de criar o commit

- Confirmar branch `AULO-LLM`, base e ausência de mudança em outras branches.
- Completar `.gitignore`; revisar nomes do stage, tamanho e diff com
  `git diff --cached --stat`, `git diff --cached --name-only` e
  `git diff --cached --check`.
- Conferir que os grupos de exclusão não entraram e que nenhuma chave/env/dado
  de sessão aparece no stage. Não imprimir valores em relatórios.
- Validar que o JPEG final não tem GPS/EXIF e que hash/proveniência/teste refletem
  a cópia distribuída. Original de Downloads permanece fora do Git.
- Executar o build frontend (`npm run build --prefix frontend`) e validar os
  testes fonte apropriados sem iniciar a simulação desligada.
- Preferir validação a partir do conteúdo candidato isolado, para não depender
  sem perceber de arquivos locais excluídos. Conferir especialmente CMake e as
  importações descritas acima.
- A primeira fase de auditoria não executou testes. A correção de privacidade
  executou os três testes do helper, a comparação real do JPEG e verificações
  sintáticas descritas abaixo. Nenhum serviço, contêiner, build ou navegador foi
  iniciado. O responsável pela integração registra os demais resultados.

## Evidência da correção de privacidade — 16/10/2026

- Fonte intocada `IMG_5593.jpeg`: 9.429.737 bytes; SHA-256
  `7c3b3d2d8b416bee184ffc0381447bed3a9a4c819651ddc2ecdf3bd0d662f4b6`.
- Asset distribuído: 9.424.414 bytes; SHA-256
  `7923ee0673dd4bbce8bc0d88beb06f67f752202ed8d710901df0aa0719e06f70`.
- Dimensões: 16366 × 3736 antes/depois. Comparação direta de todos os bytes de
  pixels decodificados por Pillow: igualdade exata, sem salvar/reencodificar.
- Todos os segmentos fora de APP1/APP13/COM são idênticos byte a byte,
  incluindo os dados de scan, tabelas e perfis ICC. SHA-256 da entropia dos scans:
  `545647ad2bd22a42a438f5948c91b4d25544242d7a3e202ca8ba89328ae5d37e`.
- A cópia original foi confrontada com o arquivo em Downloads e seu hash foi
  reconferido; nenhum original foi escrito. A limpeza removeu um segmento APP1;
  a versão final não possui APP1, APP13 ou COM e Pillow não encontra EXIF.
- `tools/panorama_asset.py` usa somente biblioteca padrão e faz parsing dos
  marcadores, inclusive múltiplos scans/stuffing/restart markers; não usa encoder.
  `tools/import_selection_prototype.py` usa esse helper em toda nova importação.
- `PYTHONDONTWRITEBYTECODE=1 python3 tools/test_panorama_asset.py`: **3 testes
  passaram**, cobrindo segmentos preservados/ICC, múltiplos scans, remoção de
  EXIF/XMP/IPTC/COM, idempotência, JPEG malformado e asset/proveniência reais.
- Sintaxe Python dos três arquivos alterados validada; `node --check
  tools/verify_selection_visual.cjs` passou. O teste visual agora compara HTTP
  com o asset do repositório, dimensões e proveniência; não depende de Downloads.
- A função de limpeza, o JSON e o template `SOURCE.md` do importador foram
  confrontados com os originais disponíveis: reproduzem exatamente o asset,
  proveniência e documento atuais sem executar a importação da UI.
- CSS aponta `lab_panorama.jpg?v=7923ee0673dd4bbc`. A cena, reflexo, recorte,
  filtros e pixels da fotografia permanecem preservados. Build/versionamento
  do iframe ficam a cargo da integração; não foram rodados nesta correção.

## Mensagem sugerida

```text
feat(hmi): estabelece baseline panorâmica integrada na AULO-LLM

Incorpora a seleção 3D com panorama GIPAR, cadastro persistente de robôs,
sessões e operação pela HMI original. Registra gateway ROS, segurança,
simulação e fontes de pesquisa necessárias ao checkout funcional.

Mantém a atuação cognitiva desativada por padrão e exclui ambientes,
pesos, mapas de sessão, evidências privadas e artefatos gerados.
```
