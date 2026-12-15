# Aproximação ao puxador por rota observada e contato antecipado

## Problema e mudança

As tentativas diretas próximas do puxador alternavam entre chegada aceita, veto de colisão e término sem progresso. Os testes com MPPI19/20 não resolveram o problema e foram retirados da seleção operacional. Esta rodada adicionou a ação oficial Nav2 Jazzy `NavigateThroughPoses`, usando uma rota com pose intermediária atrás da pose final derivada da superfície observada. Não usa coordenadas de objetos do Gazebo.

O perfil pode declarar `staging_distance_m`. O ensaio configura0,60m em arquivo próprio; o perfil operacional padrão **não foi alterado para impor esse valor**. O código confere a projeção inteira da cadeira ao longo do corredor reto e margem12cm, rejeitando desconhecido/ocupado. As posições acompanham translação e giro das observações. O Nav2 calcula a rota completa por essas poses e continua sob suavizador, monitor de colisão e último publicador independente. Não há publicador alternativo de velocidade.

`NavigationService.send_nav2_route` tem uma Action e um token para toda a missão. Mantém cancelamento, época, TF recente e validação de todas as poses. Ausência da árvore/configuração de rota recusa a aproximação; não cai silenciosamente na tentativa direta. A árvore `handle_staged_approach.xml` não tem atuação de porta, pegada ou consentimento. A configuração registra ambos os navigators, preservando a árvore/checker da missão normal.

A pose intermediária **modela a rota**, mas não é uma parada obrigatória com chegada independente. O controlador pode cortar a curva: na tentativa23, a menor distância observada à pose intermediária foi0,246m, com erro angular0,252rad. Portanto não se afirma que a cadeira parou e alinhou exatamente naquele ponto. A conferência fina é feita sobre a meta final.

## Evidências atuais

| Ensaio | Resultado | Limite de interpretação |
|---|---|---|
| Transporte ROS contra servidor de teste | Sucesso, aborto e cancelamento da Action por múltiplas poses | Não é planejador/Gazebo |
| Suíte isolada | **508 testes aprovados**, dois avisos FastAPI conhecidos | Não aprova missão manual completa |
| Tentativa21, RGB-D→Antigravity instalado→Qwen→LangGraph→Nav2 | Chegada final0,006643m/0,018797rad,67,36s; duas poses e um token | Pegada não iniciada por TF de inicialização fora da janela |
| Tentativa22 | Consultor ocupado429; nenhuma navegação | Falha real preservada |
| Tentativa23, nova percepção/missão | Chegada final0,009154m/0,013268rad,63,51s | Pegada subsequente reprovada |
| Aproximação da mão23 | Contato antecipado de um dedo; timeout de junta; pico6,266N | Sem pegada confirmada, tração, soltura/recolhimento ou travessia |
| Nova proteção, replay do trace23 | Interrompe no primeiro contato, força1,391N,147,60s; trace antigo termina168,47s | Replay, não nova atuação no Gazebo |

As duas chegadas tiveram `STATUS_SUCCEEDED`, pose/identidade conferidas e base estável antes da avaliação. As imagens, respostas do consultor, comandos tipados, logs e traces estão em `nara-sim/evidence/staged-handle-20261114`. O retransmissor de teste possui retries limitados apenas para429. A captura pode permanecer parada sem supor uma direção de porta ainda desconhecida. Nenhuma espera por modelo foi colocada no laço de controle.

A inicialização do verificador de braço agora aguarda relógio e TF passarem pelo mesmo critério de idade0..0,5s antes de enviar referências; não aumentou a janela. O ensaio23 ultrapassou essa etapa, percorreu parte do movimento de42poses e falhou após contato antecipado. Os limites8N/2Nm são de bancada e **não limites humanos clínicos**.

![Chegada Nav2 e falha subsequente de contato](../../nara-sim/evidence/staged-handle-20261114/nav2-e-contato-antecipado.png)

[Figura científica em PDF](../../nara-sim/evidence/staged-handle-20261114/nav2-e-contato-antecipado.pdf).

## Causa em investigação e correção da representação

O centroide dos pixels de profundidade corresponde à **superfície visível** do puxador, não necessariamente ao centro adequado para fechar uma mão/gripper. O braço foi planejado para esse ponto e um dedo encostou antes da pose final. A leitura separada de poses do Gazebo foi usada somente como avaliação após a falha; não alimentou o controlador ou a escolha de metas. Ainda é preciso confirmar quanto do erro vem da superfície parcial, transformação, mecanismo e geometria de abordagem.

A hipótese de puxador passa a conservar uma amostra limitada de pontos RGB-D e seus limites3D, `position_semantics=visible_surface_centroid`, `extent_status=visible_surface_only` e `opposing_surfaces_confirmed=false`. Atualizações do grafo SLAM transformam o centro e os pontos de maneira coerente. Não foi acrescentado um deslocamento fixo para fazer a mão encaixar numa porta conhecida. Pontos anteriores sem essa informação continuam evidência incompleta, não são promovidos artificialmente a um volume fechado.

`ApproachContactGuard` retém qualquer contato recebido durante aproximação, inclusive contato próprio. O adapter só pode iniciar a fase de fechamento após completar a aproximação e conferir ausência de falha. Um contato desaparecer depois não apaga a falha. O verificador usa esse gate além de força, validade dos sensores e base parada; no insucesso mantém a política de cancelar referências distantes. O novo gate foi verificado por unidade e com o primeiro contato real congelado; **ainda precisa de ensaio integrado novo**.

## Implantação e próximo aceite

A sessão principal permaneceu em uso com controle liberado; Gazebo/Nav2/gateway/ponte principal não foram reiniciados nem reposicionados. Poses da sessão do operador mudaram durante esta rodada e estão em `main-preserved.json`; não assumir origem/parada. Braço principal permanece desativado. AULO-LLM, sem commit/push; ProjectZero suspenso.

Próximos passos: adquirir geometria de pegada suficiente para distinguir superfície visível de centro/folga de mão; planejar e conferir aproximação completa com a malha observada; validar o novo veto de contato. Depois completar pegada medida e confirmação da pessoa, autorização separada, tração pelo último publicador, soltura/recolhimento, reobservação métrica da abertura e travessia. A memória de todos os objetos, consistência de instâncias e revisitas também continuam pendentes. Não declarar o objetivo integral concluído.

## Referências primárias conferidas

- [Action NavigateThroughPoses da versão1.3.13](https://github.com/ros-navigation/navigation2/blob/1.3.13/nav2_msgs/action/NavigateThroughPoses.action).
- [Árvore oficial de navegação por poses na mesma versão](https://github.com/ros-navigation/navigation2/blob/1.3.13/nav2_bt_navigator/behavior_trees/navigate_through_poses_w_replanning_and_recovery.xml).

A árvore específica do estudo mantém FollowPath e checagem fina configuradas; não copia recuperações de limpeza de costmap para a assistência manual.
