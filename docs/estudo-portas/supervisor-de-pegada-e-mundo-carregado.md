# Supervisor de pegada e identidade do mundo carregado

Atualização de 13/11/2026, AULO-LLM, worktree sem commit/push. Complementa [assistência manual](assistencia-manual-e-pegada.md). Evidências em `nara-sim/evidence/door-access-20261113`.

Etapa posterior: [ocupante, pegada e rodas](ocupante-pegada-e-rodas.md) registra abertura completa com rodas e acompanhamento da chegada Nav2. As pendências de bancada descritas nesta nota são históricas; a integração da missão completa na HMI continua pendente.

## Consentimento e sensores

`core/manual_pull.py` implementa `ManualPull`, sem publicar velocidades ou consultar modelos. Uma operação passa por `awaiting_grip` → `awaiting_consent` → `pulling` → `complete`; falhas passam para `interrupted` e nunca retomam automaticamente. A identidade inclui dono, mapa, frame, geração e época. Pose pode variar durante o trecho autorizado.

É necessário retorno recente de pegada, força, torque e erro da mão durante pelo menos 0,3 s. Confirmar a pegada gera um token de consentimento de uso único; só o mesmo dono pode autorizar o deslocamento na mesma operação. Antes dessa autorização, a saída é zero. Limites de força/torque/alcance/velocidade/distância são explícitos; **não há limite humano padrão validado**. Perfil de bancada não deve ser tratado como recomendação clínica.

Durante o deslocamento, perda de contato, força/torque excessivo, retorno antigo/inválido, divergência entre deslocamento e abertura, mudança de mapa/missão, parada ou falta de trajetória livre e alinhada interrompem a operação. A saída é apenas um pedido limitado de velocidade: o adaptador precisa aplicar a segurança e o envelope de colisão; não existe publicação direta no atuador por esse módulo.

`ArmEnvelopeInterlock` bloqueia teleoperação/Nav2 normais enquanto o braço optativo estiver estendido ou seu retorno estiver indisponível. Verifica ombro, cotovelo e punho. `core/safety_bridge.py`, o último publicador de movimento, aplica esse veto; liberar o controle não o remove. **O adaptador de tração supervisionada da cadeira ainda não está integrado**, portanto não foi adicionado um bypass genérico para conduzir com o braço estendido.

## Prova com contato real na bancada simples

`manual-grip-supervised.json` confirma:

- Ambos os dedos em contato com o puxador segundo sensores `Contacts`, com retorno de `WrenchStamped` no punho.
- Antes do consentimento separado, pedido de velocidade **0 m/s**.
- Depois da autorização de bancada, abertura **0,3485 m**, deslocamento do suporte **0,3500 m**, pico do punho **0,961 N**, ~11,67 s; estado final `complete`.
- Folha passiva, nenhum alvo publicado no motor da porta. Sem gravidade nesta bancada; não é movimento da cadeira nem validação biomecânica.

O tópico do sensor de contato precisa ficar em `sensor/contact/topic` no Gazebo instalado. O primeiro ensaio não recebia contato quando o tópico estava apenas em `sensor/topic`; falha preservada. A existência de uma inscrição ROS não prova publicação de dados do sensor.

## Braço e dedos da ocupante

O Xacro optativo ganhou articulação de punho e duas superfícies de contato nos dedos. Ombro, cotovelo, punho, inércias, limites de esforço/velocidade e sensor de força existem na geometria exportada. `assistance_arm` e `assistance_gripper` são argumentos encaminhados pelos launches. Continuam desativados por padrão, inclusive no mundo principal atualmente carregado.

`nara_arm_geometry.py` calcula FK/IK da anatomia configurada do avatar e uma aproximação acima do puxador, seguida de descida vertical, verificando alcance e limites de todas as poses. As dimensões são do avatar de estudo, não do ambiente. O cálculo não certifica caminho sem colisões, alcance de outra pessoa ou biomecânica humana. O teste usa posições de montagem explícitas, separadas da autonomia por sensores.

Ensaios iniciais de articulações sem contato produziram retorno real de junta e punho sob gravidade. Houve uma correção no verificador: a redução de juntas fixas do URDF deixa `robot_footprint` como link físico do SDF; `base_link` fica como frame e não deve ser usado como link da âncora. Os resultados iniciais anteriores a essa correção foram preservados e não provam a mesma condição de fixação.

`verify_occupant_grip_gazebo.py` ensaia a cadeira/avatar exportados sobre uma guia prismática de laboratório, sem DiffDrive/Nav2. Não é ensaio de locomoção com rodas. A versão completa com pegada ainda está em validação física; não declarar concluída apenas pelo Xacro ou pelos testes unitários.

Falhas investigadas e preservadas:

1. Montagem inicial da bancada aproximava a mão de um puxador situado do outro lado do vidro. Poses globais e pontos de contato confirmaram contato com a face traseira da folha. Isso era erro da montagem do teste, não prova de erro nas margens do motor de física.
2. Porta de vidro do estudo agora tem puxadores nas duas faces e 47,5 mm livres atrás deles. O teste usa o puxador voltado para a ocupante e verifica que mão/cadeira e puxador estão do mesmo lado da folha.
3. Alvos articulares simultâneos não descrevem toda a trajetória da mão. O ensaio passou a usar pontos cartesianos e verificação do retorno antes de avançar.
4. Uma variável de laço sombreou um callback no verificador; corrigido, sem ocultar a falha. Diagnóstico passou a arquivar poses reais e dados de contato.
5. Ganhos do controlador do avatar foram ajustados mantendo os limites de esforço/velocidade. Controle PD evita acúmulo integral durante saturação. Isso é configuração de simulação, sem validação de controle muscular humano.

## Consulta de aproximação Nav2

O contrato de `path_cost` é `(cost, reason)` e exige `expected_epoch`. A aproximação do puxador foi corrigida para respeitar esse contrato. Antes, um tuple `(None, reason)` podia ser tratado como sucesso e a ausência da época causava erro no runtime. Testes anteriores tinham um mock permissivo demais; os novos testes exigem a assinatura real e uma rota recusada não pode despachar `NavigateToPose`. Logs vermelho/verde preservados.

A solicitação de uma nova imagem agora informa quando a fila/orçamento não aceitou a captura, sem afirmar agendamento inexistente. A chave de captura não impede para sempre uma nova tentativa para o mesmo puxador.

## Reinício sem trocar de mapa ao editar arquivos

Foi reproduzida uma falha de continuidade: o gateway calculava a identidade pelo arquivo fonte mutável do mundo. Editar esse arquivo sem recarregar Gazebo criava uma nova sessão semântica, enquanto RTAB-Map seguia na base antiga.

O launch agora conserva `maps/runtime-world.sdf`, uma cópia dos bytes do mundo usado no início da sessão. Gazebo, RTAB-Map e `MapStore` usam essa mesma identidade. `MapStore` conserva também `sessions/<map_id>/manifest.json`. Alterar o fonte não troca o mapa em execução; trocar efetivamente o cenário inicia outra sessão com nova cópia. Um simulador antigo sem snapshot não é migrado silenciosamente usando um fonte possivelmente alterado.

Na sessão corrente, o mundo original carregado foi reconstruído e seu SHA-256 comparado com o manifesto preservado. O parâmetro real `database_path` do RTAB-Map apontava para `rtabmap-14b6d8b541f2.db`, concordando com o hash. A sessão temporária criada indevidamente foi preservada. Depois de backup, parada e reinício do gateway, o mapa **f1e6ab9508bf49289e17ca2cbfbe20e5** retornou `slam_session_continued`. A cadeira não se moveu. Timestamp original de criação não foi inventado durante a recuperação: o manifesto registra esse campo desconhecido e as evidências usadas.

## O que ainda falta

- Validar pegada do avatar completo até o fim e depois integrar aproximação/pegada/consentimento/tração à HMI e ao último publicador de movimento.
- Recarregar a versão final do cenário, preservando os mapas e sem confundir fonte novo com entidades antigas em execução.
- Ensaiar a missão com rodas e sensores: porta observada → alcance → chegada → pegada → autorização → abertura → soltar/recolher braço → medir vão → travessia.
- Mesa observada até chegada real, cobertura/oclusão dos objetos, identificação de cômodos/revisitas e generalização continuam pendentes do objetivo maior.

## Fontes primárias

- [Sensores de contato no Harmonic](https://gazebosim.org/docs/harmonic/sensors/) e [exemplo oficial](https://github.com/gazebosim/gz-sim/blob/gz-sim8/examples/worlds/contact_sensor.sdf).
- [JointPositionController](https://gazebosim.org/api/sim/8/classgz_1_1sim_1_1systems_1_1JointPositionController.html): parâmetros de PID, limites e comandos de posição.
- [PosePublisher](https://gazebosim.org/api/sim/8/classgz_1_1sim_1_1systems_1_1PosePublisher.html): usado só como instrumentação do teste, nunca como percepção/autonomia.
- [Motores de física](https://github.com/gazebosim/gz-sim/blob/gz-sim8/tutorials/physics.md): motores e detectores de colisão configuráveis; a hipótese de margem defeituosa não foi confirmada nesta falha.
