# Travessia interrompida antes da porta — 13/11/2026

O operador relatou escolha correta da porta direita, manobra com pequeno recuo, aproximação e parada antes de atravessar. O comando registrado foi `passe pela porta da direita`; interpretação `cross_door`, alvo `portal-2`, cerca de 898 ms. A primeira meta foi cancelada após 30 s sem progresso de distância. A meta de saída não chegou a ser enviada.

## Evidência e diagnóstico

`attempt-navigation.json` registra `EVENT_NAVIGATION_BLOCKED` com `no_distance_progress_30s` e distância restante 0,204 m, seguido de resultado cancelado. A callback substituía o motivo pela mensagem genérica “Missão cancelada”.

A configuração em uso era RegulatedPurePursuit com `allow_reversing=true`, `use_rotate_to_heading=false`, goal checker com tolerância angular 0,20 rad. O estado consultado após a tentativa indica erro angular ~0,258 rad (14,8°), acima da tolerância; a posição estava próxima da meta. Essa evidência é consistente com a falta de alinhamento final, mas não exclui um veto geométrico durante a tentativa original: não havia registro do veto por comando naquele momento.

O [código oficial Jazzy do RPP](https://github.com/ros-navigation/navigation2/blob/jazzy/nav2_regulated_pure_pursuit_controller/src/regulated_pure_pursuit_controller.cpp) confirma que o giro final é desativado quando `use_rotate_to_heading=false`. Foi integrado o [RotationShimController do Nav2](https://github.com/ros-navigation/navigation2/tree/jazzy/nav2_rotation_shim_controller), mantendo RPP como controlador primário, manobras em ré e checagem de colisão. O shim fornece alinhamento final com velocidade angular limitada a 0,25 rad/s e aceleração 0,6 rad/s². A tolerância angular não foi ampliada.

## Correções

- Watchdog reconhece redução do erro angular perto da meta, além do progresso de distância. Feedback repetido sem melhora continua cancelando.
- Motivo de cancelamento preservado no resultado, incluindo ausência de progresso. Eventos incluem erro angular e estado da ponte de segurança para próximos diagnósticos.
- Timeout de uma etapa de travessia identifica se ocorreu na aproximação ou na travessia; não informa sucesso sem confirmação Nav2.
- Configuração do controlador atualizada na fonte e carregada nos serviços. Simulador não foi resetado; mapa salvo antes do reinício dos serviços de navegação. A cadeira ficou parada.

## Validação

- 244 testes: 193 ROS/backend + 51 ferramentas, todos aprovados.
- Duas regressões novas falharam antes da correção: cancelamento perdia o motivo; giro final era tratado como falta de progresso. Ambas passaram após a mudança.
- `tools/verify_nav2_heading.py` executa o controller_server real em contêiner isolado, sem rede externa e ROS_DOMAIN_ID=216, com planta sintética de odometria/TF. Configuração antiga: erro 0,40 rad, velocidade angular zero, sem sucesso em 4 s. Nova: `STATUS_SUCCEEDED`, erro final 0,1948 rad, velocidade angular máxima 0,25 rad/s. Não movimenta NARA/Gazebo.
- Serviço atual confirmou por GetParameters: plugin RotationShimController, primary_controller RegulatedPurePursuitController, rotate_to_goal_heading=true e allow_reversing=true. Action pronta; sensores RGB-D recentes; SLAM confirmou localização.

## Limite atual

A travessia completa no Gazebo com esta configuração ainda não foi executada nesta rodada. Uma pergunta de coordenação foi enviada ao operador para não competir com seus controles. Não afirmar que o caso da porta real já passou. O pequeno recuo pode fazer parte do planejamento Reeds-Shepp; não é distância inventada pelo LLM. Novos bloqueios geométricos continuam tendo poder de veto.

Evidências em `nara-sim/evidence/door-crossing-20261113`, teste do controlador em `nara-sim/evidence/door-regression-20261113/nav2-heading.json`.
