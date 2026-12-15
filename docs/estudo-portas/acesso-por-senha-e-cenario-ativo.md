# Acesso por senha e cenário de portas ativo

## Estado verificado em 13/11/2026

Com autorização do usuário, a HMI em `http://localhost:8000/operacao` foi transferida para `nara_door_lab.world`. Gazebo contém os quatro batentes internos, `laboratory_access`, `gallery_glass`, `classroom_swing`, a mesa com cadeiras em três lados e o avatar sentado. A lista real de modelos e o feedback ROS das três juntas foram inspecionados, sem movimentar a cadeira.

A primeira ativação usou a câmera original de 1,34 m e mostrou a cabeça da ocupante bloqueando a vista frontal. A altura passou a ser argumento explícito `camera_height`: padrão **1,34 m**, estudo ocupado **1,60 m**. O suporte adicional possui visual/colisão e os transforms acompanham a geometria. Não foram escondidos objetos da câmera por máscara de visibilidade. Xacro/SDF, descrição publicada pelo robô e as duas imagens na HMI foram conferidos. É uma alternativa de montagem para estudo, não uma declaração de que a cadeira física já possui esse suporte nem uma validação ergonômica/biomecânica.

Mapa ativo após o ajuste: `f1e6ab9508bf49289e17ca2cbfbe20e5`, em `nara-sim/evidence/door-lab-session-20261113-204049/maps`. Os mapas anteriores permanecem nos seus diretórios, sem mistura de coordenadas. A sessão original antes das portas está em `nara-sim/evidence/demo-20261113/maps`, com seus contêineres preservados como `nara_research_sim_before_doors_20261113-203742` e `nara_navigation_stack_before_doors_20261113-203742`. Os arquivos `previous-session.json` em cada sessão registram a cadeia de preservação. Reiniciar um contêiner Gazebo não restaura por si só a pose transitória anterior; é necessário relocalizar no mapa ao retomar.

A validação final também revelou que a continuidade do SLAM exigia três nós, bloqueando a retomada de uma sessão nova ainda pequena. O registro agora inclui o número total de nós; um grafo de um ou dois nós só continua quando todas as suas âncoras estão presentes, com o mesmo publicador, sem retrocesso de relógio e com prova anterior localizada. Grafos parciais, publicadores diferentes e provas não localizadas seguem bloqueados. Uma nova sessão do estudo foi iniciada pelo reset normal, com backup; depois, o restart real do gateway retornou `slam_session_continued` no mesmo map_id, sem movimento. Evidência: `slam-continuity-restart.json`. O reset confirmou pose física (0,0,0), odometria e sensores.

## Fluxo de acesso

1. Entrar como administrador e abrir **Assistente → Autorizar porta**. A abertura desse painel para a cadeira e desliga a escuta de voz.
2. O dispositivo automático vem cadastrado por tópicos em `data/hmi/door-devices.json`, mas **sem senha padrão**. O administrador define a senha no formulário próprio.
3. Usar **Observar porta** quando for necessária uma captura recente. O VLM pode propor uma porta fechada; RGB-D e TF ligam o suporte visual à captura e ao mapa, mantendo a incerteza sobre vidro.
4. O administrador vincula a observação selecionada ao dispositivo instalado. A lista e a imagem permitem revisar o vínculo; não há consulta às coordenadas dos objetos no arquivo do Gazebo. Esses vínculos pertencem a um `map_id` específico.
5. Digitar a senha de acesso e solicitar a abertura. O código verifica autenticação, senha, vínculo, observação recente, localização, cadeira parada e feedback atual do mecanismo. O pedido não passa pelo LLM.
6. A posição da junta confirma a abertura. Isso não autoriza automaticamente a travessia: o vão precisa voltar a ser medido e o mapa/footprint precisam permitir a rota.

O botão de autorização aparece quando há dispositivos cadastrados. A abertura real na HMI principal ainda precisa ser ensaiada junto à porta após uma observação visual verdadeira e o vínculo do administrador. A parte física/HTTP já foi validada em cenário isolado com observação de teste explicitamente sintética.

## Implementação

- `core/door_access.py`: verificação scrypt, cinco tentativas por minuto/dispositivo, estado de operação, feedback, prazo, cancelamento e manutenção da posição atual quando interrompido. Não contém comandos de velocidade da cadeira.
- `backend/doors.py`: endpoints autenticados `/api/door-access`, `/password`, `/bind`, `/open`, `/{id}/cancel`; `DoorRuntime` publica `Float64` e recebe `JointState` do atuador cadastrado. Configuração tem permissão 0600. Erros de validação de senha não ecoam o corpo da requisição.
- `frontend/src/Components/DoorAccessPanel.tsx`: formulário separado do chat, senha limpa após a solicitação, imagem da observação, autorização e cancelamento. O estado público nunca inclui hash ou senha.
- `door_lab.launch.py`: pontes ROS/Gazebo de alvo/feedback dos dispositivos. Somente a porta automática é cadastrada para autorização remota neste fluxo; portas manuais ainda não têm assistência física implementada.
- `nara_closed_doors.py`: hipóteses de portas fechadas com captura, pose e âncora SLAM. Um plano de profundidade pode estar atrás do vidro: `depth_is_door_surface=false`, `traversable=false`. Reinício exige reobservação.
- Contexto de diálogo inclui essas hipóteses identificadas separadamente de vãos medidos. Uma tentativa de atravessar uma porta aparentemente fechada não despacha Nav2 e orienta a abertura primeiro. Quatro casos do Qwen local foram verificados sem atuação.

A continuidade de uma abertura já autorizada verifica época/mapa/parada/vínculo e retorno do mecanismo. Não exige que a folha continue aparecendo fechada na imagem original, pois ela deve se mover e essa imagem deve envelhecer. Troca de missão, reset, perda de retorno ou prazo interrompem a operação. Cancelar segura a posição atual; não solicita fechamento automático.

## Mecânica do cenário

O ensaio inicial com o mundo completo não confirmou a abertura. A inspeção do modelo mostrou uma interseção potencial do puxador com os batentes durante o deslizamento. Os trilhos das portas de correr foram afastados para trás do batente e a porta automática não recebeu um puxador manual desnecessário. O teste geométrico cobre as colisões de toda a folha/puxador durante seu deslocamento.

Depois da correção, o mundo completo, sem robô e em ROS_DOMAIN_ID=215/GZ_PARTITION isolados, confirmou: senha incorreta mantém junta em **0 m**; senha válida leva a **1,734 m em 9,18 s** (alvo 1,75 m, tolerância de confirmação 0,04 m). O caminho testado foi o endpoint HTTP de produção, a política, `DoorRuntime`, `ros_gz_bridge` e a junta física do Gazebo. A observação usada para autorizar era sintética de teste: o resultado não comprova a precisão da percepção nem a missão completa da cadeira.

## Validação e pendências

**312 testes aprovados**, build aprovado, `DOOR_ACCESS_UI_OK` e `HMI_COGNITIVE_OK`. O teste de formulário intercepta todas as requisições de abertura/parada e não atua na simulação principal. A checagem cognitiva usou uma pergunta de sensores; duas câmeras estavam ao vivo. A ocupante e a vista frontal livre foram inspecionadas na captura final. A HMI ficou em parada inicial, x=0, y=0, yaw=0; nenhuma missão de teste da cadeira foi executada nesta rodada.

Evidências em `nara-sim/evidence/door-access-20261113`: `gazebo-access-full-world.json`, `runtime-study-model.json`, `runtime-models.txt`, capturas desktop/mobile, `occupied-chair-operation.png`, logs e corpora. O primeiro ensaio com falha também foi preservado.

Continuam pendentes: aproximação completa à mesa, observação/vínculo/abertura/travessia integrados na HMI junto à porta, identificação generalizada de portas e objetos, cobertura do ambiente, auxílio/chamada a alguém por canal definido, aproximação medida ao puxador, braço articulado, pegada, contato e força durante a abertura manual. O vidro do Gazebo ainda é um proxy de colisão opaco com visual translúcido, não um modelo óptico calibrado de vidro real.

Para iniciar explicitamente o estudo a partir do outro cenário:

```bash
NARA_CONVERSATION_PROVIDER=antigravity NARA_VLM_PROVIDER=antigravity \
  bash nara-sim/tools/start_door_lab.sh
```

O script confirma parada/backup, preserva os contêineres anteriores e cria mapa próprio. `--restart` recria a sessão do estudo, preservando a anterior. O caminho do mundo só é usado para identidade de armazenamento/configuração da simulação; não é fonte de conhecimento para decidir onde a cadeira deve ir. Branch AULO-LLM; sem commit/push.
