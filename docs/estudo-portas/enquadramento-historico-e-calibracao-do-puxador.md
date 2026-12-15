# Enquadramento, histórico e calibração do puxador — 14/11/2026

## Resultado e escopo

O estudo identificou e corrigiu dois problemas distintos: a seleção de vista considerava o puxador, mas não preservava contexto suficiente da porta; uma observação negativa ou sem suporte métrico descartava o conjunto de vistas positivas anteriores. A geometria atual e o histórico passaram a ter papéis separados. Uma negativa continua impedindo aproximação/pegada; guardar evidências não é autorização.

**557 testes passaram**, com dois avisos conhecidos FastAPI. No replay das seis imagens/respostas congeladas da rodada35, a contagem após a quinta captura passou de1 para3, sem mudar caixas, respostas do modelo, tolerância de8cm ou referência do mapa. No replay33, a última contagem passou de1 para2, mantendo a recusa por suporte insuficiente. Isso comprova o efeito do código sobre essas entradas, não uma missão física completa.

A rodada35, anterior à correção de histórico, chegou às três metas móveis com contexto previsto entre84% e91%, mas não reuniu três vistas consistentes. A rodada34 terminou sem uma porta proposta pelo modelo na primeira imagem. Falhas e versões foram preservadas.

Na rodada36, foram reunidas quatro vistas, uma meta lateral foi alcançada e o diálogo real despachou a aproximação. O Nav2 confirmou chegada, mas a referência foi recusada: pelo menos duas vistas já haviam vencido. Sem pegada ou tração. A sessão principal não foi usada para movimentação de testes.

## Diagnóstico independente

O ponto que muda entre imagens é o **centróide da superfície visível**, não necessariamente o centro físico da barra. A análise das imagens33 encontrou altura observada de aproximadamente34–39cm e diferenças laterais incompatíveis com o limite de8cm. As hipóteses eram seleção de partes distintas, mudança de registro e perda de enquadramento/oclusão.

Um observador somente de leitura passou a consumir JSON de `/world/handle_navigation_validation/pose/info` dentro da bancada isolada. Ele escreve poses do modelo e da folha exclusivamente em evidência. Não publica ROS, não modifica TF e não é importado por navegação/percepção. As poses de modelo e de folha são compostas respeitando seus frames; não se trata uma pose relativa de link como pose global.

O [código primário do SceneBroadcaster Harmonic](https://github.com/gazebosim/gz-sim/blob/gz-sim8/src/systems/scene_broadcaster/SceneBroadcaster.cc) confirma a publicação de nomes/IDs e componentes de pose. O [DiffDrive da mesma versão](https://github.com/gazebosim/gz-sim/blob/gz-sim8/src/systems/diff_drive/DiffDrive.cc) calcula odometria com posições das juntas das rodas; ela não é ground truth de movimento. Cópias e SHA-256 foram arquivados em `references/`.

### Calibração curta

Depois do terminal da missão34, um operador de teste separado solicitou quatro capturas: direção inicial, +0,30rad, −0,30rad e retorno. Os comandos eram relativos, sem ler poses do simulador para decidir movimento, sob o publicador e veto de colisão normais. Foram arquivados RGB-D, TF local e calibração óptica→corpo.

Na análise posterior, aplicou-se um único alinhamento rígido na primeira captura para remover a origem arbitrária de cada estimador. Não se reajustaram as outras câmeras ao oráculo. A diferença temporal de pareamento ficou entre6ms e26ms.

| Captura | Erro de translação da câmera | Erro angular | P95 dos pontos observados |
|---|---:|---:|---:|
|0|0 por construção|0 por construção|0 por construção|
|1|2,13mm|8,40mrad|16,25mm|
|2|5,36mm|8,30mrad|19,49mm|
|3|9,36mm|2,69mrad|12,39mm|

Mapa e odometria coincidiram nessa sequência curta. O P95 é espacial, calculado sobre pontos de uma superfície selecionada pelo oráculo **somente para diagnóstico**, não um percentil de precisão de todos os trajetos/objetos. Quatro giros curtos não validam manobras extensas, travessia ou pegada. A medição enfraquece uma explicação por erro fixo grande de calibração, mas não identifica sozinha toda deriva durante navegação.

![Comparação curta com oráculo isolado](../../nara-sim/evidence/handle-view-consistency-20261114/calibracao-curta-oraculo.png)

O script de calibração adquiriu as quatro imagens, mas chamou `stop_robot` com assinatura incorreta no `finally`; terminou exit134. A versão com falha foi preservada, a chamada foi corrigida e o contêiner encerrado. A aquisição de dados não é apresentada como um encerramento bem-sucedido do script. Não foi repetido aquele percurso só para obter um log verde.

O observador35 iniciou antes da entidade do robô existir e terminou com zero amostras. Isso foi documentado; nenhuma precisão35 é inferida desse arquivo vazio. O observador posterior aguarda de forma limitada a formação da cena, ainda recusando nomes duplicados/incompatíveis. Não se preencheu o oráculo ausente com odometria.

## Seleção de vistas preservando contexto observado

`inspection_candidates(..., context_points=...)` aceita o contorno3D **já medido** da superfície. Além de manter os pontos do puxador dentro da imagem, projeta esse contorno na câmera calibrada candidata e calcula sua fração visível por interseção de polígonos. Retém pelo menos75% do contexto observado dentro de uma margem de2% da imagem. Geometria inválida ou contexto impossível produz nenhuma proposta; não se inventam dimensões ocultas da porta.

Permanecem os requisitos de baseline≥25cm, paralaxe≥0,20rad, margem8% para o detalhe, lado observado da superfície, footprint completo em área conhecida e margem de colisão12cm. O planejador Nav2 continua verificando o trajeto antes da Action. Previsão de campo de visão não prova ausência de oclusão ou semântica correta na foto futura.

Na reprodução geométrica da primeira captura33, a antiga primeira opção preservava57,19% do contexto. A primeira opção nova preservou96,89%. Essa reprodução usa uma grade livre explicitamente sintética para isolar o enquadramento; não é prova de alcançabilidade. No ensaio35, as metas efetivamente despachadas tiveram frações previstas83,91%,90,65% e85,15% e todas foram alcançadas, mas a percepção ainda falhou. Portanto, a melhora de enquadramento não resolve sozinha a semântica e o histórico.

Testes verificam o contexto visível, rejeição de mapa ocupado/desconhecido, contexto inválido/impossível e invariância sob mudança de origem/rotação do mapa. O comportamento anterior sem contexto continua disponível para chamadores sem contorno medido. Essa seleção está conectada ao verificador de inspeção; ainda não constitui a sequência automática da HMI.

## Histórico métrico com revalidação

`ClosedDoorObservations` mantém um ledger privado, volátil e limitado a12 observações de puxador por porta. Cada registro conserva ponto, pose da câmera/cadeira, âncora de captura, frame, timestamp e recebimento originais. Não é renovado por projeção, repetição da mesma imagem ou visualização. Registros vencidos há120s são descartados; o ledger não é exportado como autoridade atual nem restaurado do disco. Reset recria o módulo.

Ao receber uma observação atual com suporte métrico, `consistent_handle_history` busca um subconjunto de vistas independentes compatível com o ponto atual, usando as âncoras individuais no mesmo grafo. Exige distância≤8cm também **entre todos os pares selecionados**, evitando encadear pontos incompatíveis por transitividade. A seleção é gulosa e limitada; não se afirma solução ótima global de correspondência.

Uma negativa visual ou ausência de geometria mantém `handle=None` e vistas ativas vazias. O histórico privado pode permanecer, mas só uma observação nova sustentada pode recuperar um conjunto compatível. Inferências com timestamp anterior ao último registro da porta são ignoradas: uma resposta atrasada não apaga uma negativa mais recente. Imagens duplicadas não somam vistas.

`snapshot()` reavalia posição, atualidade e independência das vistas depois de aplicar **cada âncora individual**. Uma otimização que afasta os pontos rebaixa a contagem imediatamente, mesmo que não tenha chegado nova imagem. A diversidade óptica é calculada apenas sobre as vistas ainda consistentes. Não se usa odometria local para inflar esse suporte global.

Uma regressão antiga esperava três vistas depois de deslocar uma âncora20cm emX e outra30cm emY. Essa expectativa preservava suporte espacialmente incompatível. O teste continua verificando as âncoras sem aplicação dupla, mas agora exige duas vistas atuais e três registros brutos preservados. Um novo teste verifica explicitamente o rebaixamento3→2 por otimização e o bloqueio completo por negativa posterior. Isso reforça a consistência, em vez de aumentar a tolerância para obter aprovação.

Os testes ficaram vermelhos antes da implementação para perda de histórico, descarte por outlier e retomada indevida por inferência antiga; depois passaram. A suíte completa terminou com557 aprovados e dois avisos conhecidos.

## Execuções e versões

- **34:** sem porta proposta na primeira imagem; não houve sequência de observação Nav2 ou pegada. Observador externo válido; calibração curta posterior com quatro capturas e falha de encerramento preservada.
- **35:** dois giros iniciais de operador de teste, seguidos de três metas móveis com contexto. As três Actions succeeded; contagens1,2,2,nenhuma,1,1. Missão recusada. Oráculo35 falhou no aquecimento, zero amostras.
- **Replay35 com histórico:** mesmas imagens/caixas/respostas/grafos; contagens1,2,2,nenhuma,3,3. Replay33 termina com2 e continua recusado. Relógio relativo de captura no replay não comprova latência/TTL em operação real.
- **36:** quatro vistas consistentes, uma Action de inspeção lateral succeeded com contexto previsto95,61%, diálogo real “Atravesse a porta à frente”→oferta de ajuda/aproximação→“Prefiro que se aproxime do puxador”. A Action final também succeeded. O verificador, porém, recusou a referência na chegada; nav_exit=1/grip_exit=125, sem pegada. A navegação final durou58,94s; ao fim do trace, as idades das quatro capturas eram159,89/138,26/118,97/84,40s. As duas primeiras estavam vencidas: mesmo sem qualquer outra inconsistência restariam no máximo duas vistas, abaixo das três exigidas. Não se elevou120s nem se reaproveitaram imagens como novas. Próximo trabalho é renovar a percepção durante a aproximação, sob orçamento e cancelamento da própria missão.

O observador36 registrou3404 amostras, incluindo espera de88 mensagens de aquecimento, e encerrou após o terminal. No pareamento das quatro capturas, diferenças temporais6..22ms. Após o deslocamento lateral, a diferença de posição da câmera foi90,42mm na odometria e8,77mm no mapa; a diferença angular foi36,09mrad/22,53mrad. O P95 espacial da superfície de teste foi80,39mm/52,04mm. Esses dados são uma rodada, com alinhamento inicial e subconjunto do oráculo, não precisão universal ou validação de pegada.

![Inspeção36 e comparação independente](../../nara-sim/evidence/handle-view-consistency-20261114/inspecao36-oraculo.png)

O verificador passou a arquivar snapshot/grafo/resultado de resolução antes de uma recusa final em rodadas futuras. Isso foi acrescentado depois da execução36; não se inventou retroativamente um snapshot terminal ausente. O diagnóstico de vencimento acima usa os timestamps monotônicos realmente guardados nos pacotes36 e no trace final.

Os giros iniciais são comandos explícitos de operador de teste, **não autonomia da HMI**. A exigência de paralaxe não é satisfeita apenas por esses giros: o verificador exige a observação com deslocamento antes de aprovar. Cada rodada faz novas consultas ao modelo, portanto comparações entre rodadas não isolam causalidade estatística. O replay de entradas congeladas isola a alteração de software.

Evidência: `nara-sim/evidence/handle-view-consistency-20261114`. `source/` corresponde ao diagnóstico34; `source-framing/` ao enquadramento35; `source-history/` ao código36. Cada diretório tem manifesto SHA-256. Preservados logs, imagens, pacotes, grafos, propostas, oráculos válidos e falhos, calibração, figuraPNG/PDF e testes vermelhos/verdes.

## Pendências do objetivo completo

Ainda é necessário validar a missão manual integral pela HMI: inspeção automática, chegada, alcance/pegada, confirmação da pessoa e autorização de tração separadas, abertura supervisionada, soltura/recolhimento, medição nova do vão e travessia. Também continuam pendentes cobertura/revisitas de todos os objetos e reconhecimento robusto sob variação de aparência. Não houve treinamentoYOLO novo nem garantia universal de percepção. AULO-LLM, sem commit/push; ProjectZero suspenso. A principal permanece fora das atuações de teste.


## Estado após recarga e próximo trabalho

Gateway recarregado com backupSLAM=done. O script antigo verificou HTTP online antes da descobertaDDS e leu a pose inicial0; sua asserção de preservação falhou. O relatório com falha foi preservado. Uma consulta posterior, depois de RGB-D/TF e scans atuais, confirmou mesma pose9,907/0,457/−0,238, mesmo mapa3b11cc8de1704aa686acf4bfc4c621e3 e parada ativa. Gazebo/Nav2/ponte não reiniciaram; não houve segundo restart para sanar a leitura antecipada. O helper futuro agora aguarda os sensores antes de comparar pose. O histórico/revalidação está carregado na principal; a seleção ativa de vistas continua no verificador de estudo.

Próxima implementação: observação assíncrona vinculada ao token/época/geração da aproximação, usando fila e orçamento existentes para obter vistas novas enquanto o Nav2 executa. Parada, cancelamento, reset ou troca de missão encerram a solicitação; o modelo não recebe autoridade de velocidade. Chegada sem referência suficiente deve informar necessidade de reobservação e manter a mão parada. Não ampliar TTL nem inventar uma observação para concluir.
