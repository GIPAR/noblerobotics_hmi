# Exploração: progresso Nav2 e orientação de novas vistas

Registro de 14/11/2026, `AULO-LLM`, sem commit/push. Continuação do [cenário novo carregado](cenario-carregado-2026-11-14.md). Ensaios motores apenas em contêineres sem rede externa, domínio ROS 216 e partição Gazebo própria; a sessão principal não foi movimentada.

## Falhas reproduzidas

O ensaio RGB-D anterior tinha sete análises, mas nenhuma meta alcançada. A nova instrumentação registrou posição, estado/feedback/eventos Nav2, sensores e grades de ocupação nos pontos de falha.

1. A cadeira reduziu a distância restante de aproximadamente 4,9 m para 0,45 m e, mesmo avançando, recebeu cancelamento por 30 s sem progresso. `NavigateToPose` pode emitir distância inicial zero antes da primeira rota: o mínimo de distância ficava em zero e nenhum avanço posterior o melhorava. O retorno real seguinte confirmou dois zeros iniciais, pose junto à origem no frame `map`, seguidos por uma rota de aproximadamente 5,12 m. A regressão unitária falhou antes da correção.
2. Uma vista para trás podia ser escolhida quando os footprints inicial e final cabiam no corredor, mas a frente comprida da cadeira atravessaria uma parede durante o giro intermediário. A regressão construiu esse caso sem usar coordenadas ou identidade do cenário de estudo e falhou antes da correção.

## Correções

`NavigationService._feedback` só atualiza o mínimo com distância finita e coerente com a pose no mapa. A rota não pode ser menor que a distância em linha reta, considerada uma margem de discretização de 0,35 m. Sem pose válida, zero não comprova progresso. Feedback inconsistente aparece com distância indisponível. O progresso de alinhamento final usa proximidade geométrica ao destino.

O monitor de 30 s, a checagem de progresso da exploração, a época de missão e os vetos da ponte de segurança foram preservados. Não se aumentou o tempo limite para esconder a falha.

`best_heading` ordena o ganho previsto das vistas e verifica também o arco mínimo de giro desde a orientação estimada de chegada. O passo angular limita o deslocamento do canto do footprint a meia célula. Todas as amostras devem estar em espaço conhecido livre. Isso seleciona observações; Nav2 e o interlock final continuam responsáveis pela trajetória executada.

## Cobertura visual e limites de inferência

O planejamento usa calibração e extrínsecas da câmera, oclusão na grade e histórico das **análises concluídas**, ancorado na pose original e corrigido por SLAM. Posição já percorrida não significa direção já observada. As capturas conservam raios de profundidade medidos; ganho de uma vista futura é previsão, não cobertura confirmada.

Inspeções continuam assíncronas e por eventos. O teto anterior de três requisições por visita foi substituído por orçamento de doze, com fila/TTL/cooldown, novidade de pose e ganho visual. Esse teto é um orçamento computacional; não prova que todos os objetos foram vistos. O Antigravity recebe o JPEG real por transporte de arquivos vinculado a SHA-256 no ensaio, sem receber ferramentas de robô.

O adaptador visual limita descrições excessivamente longas e omite entradas individuais com caixas inválidas, registrando normalização; não adivinha coordenadas inválidas. Erros de contrato geral continuam recusados.

## Evidência comparativa

Todos os mundos de teste das três rodadas possuem os mesmos bytes (`b4753b7e4c319827…`). A simulação e as respostas visuais não são determinísticas; as rodadas não constituem benchmark controlado de desempenho geral.

| Rodada | Horizonte | Metas alcançadas | Análises concluídas | Resultado |
| --- | --- | --- | --- | --- |
| `room-navigation-probe-20261114` | ~120 s | 0 | 12 | Falhou; cancelamento indevido observado |
| `room-navigation-watchdog-20261114` | ~120 s | 2 | 3 | Falhou no mínimo de quatro análises no instante final |
| `room-navigation-sweep-20261114` | 180,7 s | 4 | 12 | Passou no gate delimitado de navegação/observação |

A rodada final enviou cinco metas, percorreu aproximadamente 21,464 m, não registrou falhas/recuperações e terminou com a quinta meta em execução. O teste a cancelou explicitamente ao encerrar. Os logs nativos contêm quatro `Goal succeeded`. Visibilidade 2D estimada no último snapshot: 36,81 m²; depende da grade corrente, podendo diminuir com atualizações. Não é área semanticamente conhecida nem porcentagem de objetos.

Doze requisições visuais tiveram doze respostas. Foram registradas **13 hipóteses de objetos**, das quais apenas duas sustentadas por múltiplas vistas; dez propostas VLM e uma proposta do detector. Há fragmentação e rótulos conflitantes (cadeira/banco/sofá/poltrona) e mesas sem suporte suficiente. Não afirmar que treze móveis distintos existem ou que o mapeamento completo está resolvido.

Suíte: 376 testes aprovados, dois avisos de depreciação FastAPI. Os logs do harness preservam avisos `Destroyable` na limpeza posterior ao término; falta aguardar todas as tarefas antes de destruir o nó. A evidência das quatro chegadas foi conferida independentemente nos logs Nav2.

## Implantação e rastreabilidade

Gateway e ponte reiniciados somente depois de confirmar parada, ausência de missão e backup normal do mapa. Gazebo/Nav2 principais não foram reiniciados. Mapa `3b11cc8de1704aa686acf4bfc4c621e3` retomou `slam_session_continued`; pose principal `(0,0,0)`, parada ativa e exploração inativa. `HMI_COGNITIVE_OK` após a atualização.

Artefatos em `nara-sim/evidence/room-navigation-sweep-20261114`: `source-provenance.json`, `verified-source/`, `tests.log`, `navigation.log`, `vision.log`, `run-1/result.json`, `samples.json`, `feedback.jsonl`, capturas/respostas, malha e memória semântica. Vermelho/verde e execução anterior preservados em `room-navigation-probe-20261114`.

Próximos requisitos ainda não aceitos: identidade e cobertura dos objetos durante navegação, transições/revisitas entre cômodos, diversidade de ambientes e missão manual completa com pegada/força/soltura/recolhimento. O sucesso deste ensaio não conclui o objetivo global.
