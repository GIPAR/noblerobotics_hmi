# Troca autorizada do cenário — 14/11/2026

O usuário escolheu trocar imediatamente para o cenário novo, preservando o cenário e o mapa anteriores. A operação ocorreu na branch `AULO-LLM`, sem commit/push, sem movimentar a cadeira.

## Preservação e identidade

- Backup físico dos mapas anteriores: `nara-sim/evidence/scenario-switch-20261114-082129/previous-maps.tar.gz`, com SHA-256 e configuração dos contêineres em `backup.json`.
- Diretório anterior intacto: `nara-sim/evidence/door-lab-session-20261113-204049/maps`, mapa `f1e6ab9508bf49289e17ca2cbfbe20e5`.
- Contêineres anteriores preservados como `nara_research_sim_before_doors_20261114-082149` e `nara_navigation_stack_before_doors_20261114-082149`.
- Nova sessão: `nara-sim/evidence/door-lab-session-20261114-082149/maps`, mapa `3b11cc8de1704aa686acf4bfc4c621e3`.
- O arquivo `runtime-world.sdf` dessa sessão tem exatamente os bytes do fonte `nara_door_lab.world` usado no lançamento. Não se reutilizaram coordenadas do mapa antigo.

O novo snapshot contém as portas e batentes do estudo, incluindo folhas manuais passivas. O braço de assistência permanece desativado no lançamento padrão. A troca de mundo não equivale à validação da missão de pegada, tração e recolhimento.

## Correção de dependência do filtro

`SelfDepthFilter` importava `nara_rgbd_mapping` durante o processamento apenas para converter TF em matriz. Isso introduzia dependências da IA no processo de navegação. `transform_matrix` foi movido para `nara_mapping`, que depende de NumPy e biblioteca padrão, mantendo a importação anterior compatível. O filtro importa diretamente esse módulo geométrico.

A importação foi verificada no próprio `nara-sim:jazzy`, sem instalar a camada IA. O tópico de status do filtro retornou 1.885 pixels internos removidos em uma amostra real. Isso comprova processamento nessa amostra, não precisão geral do filtro.

## Verificações

- 374 testes aprovados, com dois avisos conhecidos de depreciação FastAPI.
- Build da interface aprovado; aviso existente sobre tamanho do pacote Three.js.
- `bt_navigator` em estado `active [3]`, Action disponível e mapa recebido.
- `HMI_COGNITIVE_OK`: login, seleção, duas câmeras reais, resposta à pergunta de sensores e link LangGraph; sem movimento.
- Captura da HMI inspecionada: ZED frontal, câmera da ocupante e mapa lateral presentes.
- Cadeira em `(0, 0, 0)`, parada inicial ativa e exploração inativa ao encerrar a verificação.

Relatório e imagem em `door-lab-session-20261114-082149/runtime-check.json` e `cognitive-hmi.png`. O mapa inicial também foi solicitado ao mecanismo normal de salvamento; resultado em `initial-map-save.json`.

## Limites e pendências

O último ensaio isolado de exploração com RGB-D filtrado continua reprovado: três metas enviadas, nenhuma alcançada, sete imagens analisadas e 26,48 m² de cobertura visual estimada. A expansão das observações não comprova chegada, classificação correta ou exploração completa. Cancelamentos/alinhamento e revisitas precisam de diagnóstico e novos ensaios isolados.

Não houve teste motor na sessão principal, configuração de senha padrão, publicação de mensagens externas ou habilitação do braço. A porta automática exige configuração administrativa explícita. Recolhimento sob limite de força e missão manual completa seguem pendentes.
