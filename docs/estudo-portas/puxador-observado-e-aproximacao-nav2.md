# Do puxador observado à aproximação pelo Nav2

Registro de 14/11/2026 na `AULO-LLM`, sem commit/push. Complementa [a tração no último publicador](tracao-no-publicador-de-seguranca.md), que foi validada separadamente em montagem de bancada. Este documento registra a etapa de **aproximação derivada da câmera**, não a missão completa de abertura.

## Resultado verificado

No contêiner isolado `nara_handle_navigation_11_20261114`, a NARA recebeu imagens e profundidade reais do Gazebo. O Antigravity instalado propôs a porta e o puxador; a geometria RGB-D sustentou a posição em três vistas. O Qwen local interpretou duas mensagens sucessivas: pedido de travessia e escolha de aproximação. O LangGraph conservou a referência à mesma observação. O código calculou a posição da cadeira e consultou a rota; o Nav2 executou a aproximação.

O resultado foi `STATUS_SUCCEEDED=4`, sem autorizar pegada ou tração. A verificação independente de pose, identidade da missão e mapa aceitou `stage=at_handle`, `invalidated=false`. Erro final no mapa: **0,03795 m** e **0,02145 rad (1,23°)**. Esses números são erros relativos à meta medida no mapa, não precisão absoluta contra levantamento externo nem garantia de alcance humano.

O cenário de avaliação tem disposição própria e uma folha passiva. Sua configuração é usada apenas para montar o teste. Coordenadas e nomes do mundo não entram no reconhecimento, na interpretação da frase ou na escolha da meta. A posição da aproximação é calculada a partir do puxador observado, perfil de alcance e grade livre. O ensaio de aproximação usa a plataforma e sensores, sem comandar o avatar; o ensaio mecânico do avatar permanece uma evidência separada.

## O que falhou antes e por quê

| Evidência preservada | Encontrado | Correção ou limite |
| --- | --- | --- |
| Rodadas iniciais | O VLM via esquadria, mas retornava `state=unknown`; a memória descartava a observação | Registrar `unknown_hypothesis` sem declarar porta aberta ou fechada |
| `attempt-2/3/4` | A descrição geral confundia barras pequenas com objetos atrás do vidro | Inspeção específica, sob demanda, com recorte guiado pela profundidade |
| `attempt-5` | O teste pediu liberação antes de receber scan/status recentes | Aguardar prontidão e confirmação de época; veto preservado |
| `attempt-6` | Uma confirmação visual seguida de incerteza apagava o puxador | Rastreamento por profundidade nova, consistente com a hipótese visual anterior |
| `attempt-7` | Retomada LiDAR aguardava evidências específicas do RTAB-Map | Continuidade métrica conservadora para grade idêntica e mesmo publicador |
| `attempt-8` | Giro temporizado não produzia separação angular suficiente | Reusar o controlador de giro com odometria; não reduzir o requisito de vistas |
| `attempt-9` | Duas respostas consumiram a validade de 20 s da captura | Renovar geometria somente quando uma nova imagem RGB-D medir a mesma estrutura |
| `attempt-10` | Nav2 comum aceitava uma chegada aproximada demais para o puxador | Perfil específico de controle e chegada fina; a guarda externa não foi ampliada |

Todas essas rodadas continuam no diretório de evidências; o resultado final não deve ocultar a evolução e as falhas. Há também uma comparação inicial de XML que falhou por formatação. Comparação estrutural posterior confirmou colisões da folha inalteradas; ela não representa falha mecânica.

## Percepção: duas tarefas visuais e geometria

`VisualObservation` continua descrevendo a cena. A inspeção adicional usa `VisualHandleDetail`, com somente `candidate=pull_handle|other|uncertain`, caixa normalizada e descrição. O recorte não precisa conter a porta inteira; a tarefa é reconhecer uma possível peça de agarrar, não classificar o cômodo ou autorizar movimento.

O endpoint do consultor aceita apenas tarefas enumeradas e schemas impostos pelo servidor. O cliente não fornece prompt, ferramentas ou comandos de atuação. O Antigravity continua sem ferramentas de robô; suas sessões pertencentes ao ensaio seguem a limpeza existente. O Qwen roda localmente. Não foi usado ProjectZero nem uma API de IA paga nesta etapa.

`handle_candidates()` encontra saliências diante do plano de uma esquadria proposta visualmente. Usa profundidade, tamanho físico e suporte de pixels, sem cor, nome ou inventário do Gazebo. A saliência sozinha **não é um puxador confirmado**: escolhe a região para inspeção. A caixa aceita conserva a interseção entre a indicação visual e os pixels do candidato, evitando usar o fundo como posição da peça. Intrínsecas e transformação continuam sendo as da imagem original, não as do recorte ampliado.

Uma hipótese visual anterior pode ser acompanhada em outra vista se a profundidade medir uma única saliência consistente a menos de 8 cm. Uma abstenção do VLM não apaga automaticamente essa hipótese, mas uma resposta visual `other` impede o rastreamento por essa via. Ausência de suporte novo não conta como evidência. As três vistas são distintas em orientação; não constituem triangulação estéreo com três posições independentes.

O rastreamento rápido na mesma pose renova a idade geométrica apenas com um pacote novo e concordância de plano/puxador. Repetir o pacote, perder o primeiro plano ou girar a câmera não renova pixels antigos. O contador de vistas, imagem de origem e instante original permanecem preservados. A interpretação semântica expira após dois minutos mesmo se a geometria continuar. O sistema não conclui que vidro é passagem livre.

![Três vistas reais do ensaio](../../nara-sim/evidence/handle-navigation-20261114/puxador-multivista.png)

## Aproximação compatível com o braço configurado

O perfil explícito de estudo `config/handle_reach_study.json` está expresso em `robot_footprint`. Inclui a transformação de `base_link`, deslocamento longitudinal de 0,13395 m, lateral de 0,615 m e somente mão direita. Não é alcance padrão de uma pessoa.

Com `align_to_surface=true`, as propostas ficam paralelas ao plano observado e do lado em que o robô está, considerando a mão configurada. Rotacionar ou transladar o cenário rotaciona/translada as propostas: não há preferência por eixo do mundo. A grade ainda deve confirmar espaço livre para todo o corpo e a aproximação; `ComputePathToPose` precisa aceitar uma rota. A normal observada não comprova a direção do trilho; abrir a folha é outra operação.

O perfil fino é selecionado internamente pela configuração `NARA_HANDLE_NAV_BT`, que aponta para `config/handle_approach.xml` acessível ao servidor Nav2. O modelo não recebe nem escolhe esse caminho. O BT seleciona `HandleApproach` e `handle_goal_checker`; o perfil comum continua selecionando os seus próprios plugins.

O verificador fino usa `StoppedGoalChecker`, 4 cm / 0,04 rad, e exige baixa velocidade ao concluir. O controlador de aproximação tem velocidade desejada de 0,08 m/s. A configuração comum de 25 cm / 0,20 rad foi preservada. O BT padrão é gerado a partir do XML da versão instalada do Nav2, com o verificador comum explicitamente selecionado. A configuração fina foi carregada e executada na pilha isolada; não foi ativada no Nav2 principal.

Essa escolha por missão é suportada pelo [FollowPath do Nav2 Jazzy](https://docs.nav2.org/jazzy/configuration_and_development/configuration_guide/core_servers/bt_plugins/actions/FollowPath/). O requisito de parar vem do [StoppedGoalChecker](https://docs.nav2.org/jazzy/configuration_and_development/configuration_guide/core_servers/controller_server/controller_server_plugins/stopped_goal_checker/). São referências de configuração; os erros e tempos acima vêm dos artefatos locais.

## Continuidade da memória com LiDAR

O gateway passa a conservar também uma impressão da grade de ocupação: conteúdo, resolução, origem, frame, identificador do publicador ROS e instante. Uma sessão anteriormente localizada só pode continuar por essa via se a grade for **idêntica**, o publicador for o mesmo e o relógio não recuar. A retomada não substitui o caminho de relocalização de um grafo de poses já existente. Mudança de grade, origem, resolução, frame, publicador ou sessão previamente não localizada impede a promoção.

`metric-restart/metric-resume.json` registra dois gateways sequenciais parados, com mesmo mapa e publicador SLAM real. A segunda inicialização retornou `metric_session_continued`, sem liberar movimento. Isso valida um reinício do gateway enquanto o SLAM continua vivo, não a relocalização depois de reiniciar o SLAM ou visitar outro ambiente. O critério exato pode recusar uma retomada legítima quando a grade muda; nessa situação é necessária relocalização independente.

## Cenário e evidências para reprodução

A folha de vidro recebeu seis elementos visuais: quatro suportes dos puxadores e duas faces de faixa fosca. O esquema físico de contato, colisões, massas e mecanismo passivo da folha foi preservado. Esses detalhes não são regras de percepção. A variante refinada foi usada apenas no ensaio isolado; o snapshot do mundo principal permanece preservado.

Artefatos em `nara-sim/evidence/handle-navigation-20261114`:

- `attempt-11/view-*.npz`, `capture-*.json` e `observed-*.json`: sensores, calibração, pose e observações;
- `attempt-11/request-*.json` / `response-*.json`: oito consultas reais vinculadas por nonce e hash; as três imagens gerais também foram conferidas contra o hash do pacote RGB-D arquivado;
- `attempt-11/dialogue.json`, `arrival.json`, `trial.done.json`: duas mensagens, referência conservada, resultado e guarda de chegada;
- `review.json`, `accepted-source/`: verificações dos artefatos e hashes do fonte, mundo e imagem Docker;
- `puxador-multivista.png` / `.pdf`: figura das três vistas;
- `metric-restart/`: reinício parado com publicador LiDAR real;
- `tests-precision-profile.log`: **467 testes aprovados**, dois avisos FastAPI conhecidos.

As consultas visuais gerais e de detalhe consumiram aproximadamente 12–14 s por vista nesta rodada. Os dois turnos Qwen levaram 5,79 s e 2,46 s sob essa carga. Não são números de tempo real nem latência garantida. A inferência continua fora do laço de segurança e não fornece velocidade aos motores.

## O que ainda falta no objetivo completo

A chegada localizada e a bancada de pegada/tração/soltura ainda são ensaios separados. Faltam o encadeamento pela HMI, atualização espontânea do diálogo após chegada, verificação do alcance na pose final, aproximação e recolhimento do braço contra o espaço observado, sensores de pegada/força e leitura de abertura sem depender do encoder da folha de teste. Depois de soltar, o vão deve ser medido novamente antes da travessia. A validação biomecânica continua ausente.

Também seguem pendentes cobertura de todos os objetos, qualidade da associação de instâncias, cômodos/revisitas, variações de aparência/oclusão e a missão completa da porta automática e da porta articulada. A enumeração atual de funções de cômodo ainda é limitada e precisa evoluir para ambientes desconhecidos. Uma imagem não cobre superfícies ocultas nem substitui exploração. A malha representa o observado, não uma reconstrução completa garantida da sala.
