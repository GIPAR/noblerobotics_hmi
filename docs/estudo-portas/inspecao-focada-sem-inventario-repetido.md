# Inspeção focada sem repetir o inventário — 14/11/2026

## Problema e mudança

O ensaio 40 de aproximação ao puxador terminou sem completar a missão. Cada vista repetia a descrição da sala antes de consultar o detalhe da porta. As latências registradas variaram de 10,465 a 37,952 segundos; a expiração e a diversidade insuficiente das vistas continuaram impedindo a etapa final. Remover uma consulta redundante não comprova que esses outros problemas estejam resolvidos.

Quando existe uma região selecionada e corroborada pela profundidade da captura atual, `MappingService._extract_focused_door` pergunta diretamente sobre a porta. Na inspeção de puxador, pode acrescentar uma segunda consulta sobre o detalhe. A consulta usa o contexto da mesma imagem. Não reutiliza a classificação antiga como uma resposta positiva e não autoriza movimento. Sem região sustentada ou localização válida, mantém a descoberta pela cena completa.

A porta aberta ou uma resposta explícita de que o alvo não é porta revoga a evidência de puxador. Resposta inválida ou incerta não cria evidência positiva. O carimbo e o frame do batente precisam corresponder à captura. O trecho antigo duplicado da inspeção do batente foi removido.

As capturas `door_detail` permanecem no histórico, mas não contam como vistas independentes de um cômodo, não votam na classe e não acrescentam suas descrições à síntese do ambiente. Isso também se mantém quando um frame é enriquecido/reprocessado.

## Validação

- `bash tools/verify_cognitive_tests.sh`: **623 testes passaram**, dois avisos de depreciação FastAPI.
- Regressões: descoberta sem localização, classificação nova de abertura sem consulta ao puxador, transformação do recorte às coordenadas da imagem, preservação do polígono de suporte, memória e síntese sem contaminação por detalhes.
- Replay offline real com Antigravity instalado: `attempt-40/view-1.npz`, observação anterior `observed-0.json`, poses SLAM arquivadas; nenhum nó ROS ou comando de movimento.
- Duas chamadas: `door_region` 8,131 s e `door_handle` 7,625 s; total 15,877 s. O modelo respondeu `unknown / glass_sliding` e propôs um puxador. Isso comprova o fluxo focado e uma resposta estruturada; não comprova o mecanismo real, alcance seguro, qualidade métrica do puxador ou abertura da porta.
- Não é benchmark controlado nem garantia de latência. O replay usa uma captura arquivada; não constitui evidência nova para o robô em execução.

Evidências: `nara-sim/evidence/focused-door-inference-20261114/`: testes, script/replay, respostas, hashes dos arquivos e registro do reload. Sessões próprias do consultor: zero pendentes após a rotina de limpeza; não afirma eliminação de retenção remota.

## Limites e próximos passos

A [travessia observada](travessia-observada-e-precisao-temporaria.md) passou em simulações isoladas frontal e lateral, com Nav2 e transição registrada. A [inspeção do vidro esquerdo](inspecao-do-batente-selecionado.md) ainda tem falha semântica documentada. Esta alteração não torna a missão manual integral concluída nem valida o inventário/cobertura de todos os ambientes. Próximo teste: medir se a inspeção focada mantém vistas válidas durante aproximação real no simulador isolado, antes de ensaiar pegada/tração.

## Implantação confirmada

Gateway recarregado após backup SLAM `done`. Pose `[9.907,0.457,-0.238]`, mapa `3b11cc8de1704aa686acf4bfc4c621e3`, localização `slam_match_observed`, parada ativa e navegação idle iguais antes/depois. Gazebo, Nav2 e segurança não reiniciaram. Configuração preservada em memória/arquivo temporário privado, removido após validação. Nenhum movimento na sessão principal.
