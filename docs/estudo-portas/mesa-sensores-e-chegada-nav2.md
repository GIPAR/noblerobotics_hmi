# Mesa observada: identidade multivista e chegada física pelo Nav2

Registro de 13/11/2026 (Bahia), AULO-LLM, sem commit/push. Complementa [mesas observadas e pesquisa de portas](README.md) e [pegada da ocupante](ocupante-pegada-e-rodas.md).

## Resultado e escopo

Uma NARA com a cinemática, rodas, câmera RGB-D e sensores do projeto chegou à vaga livre diante de uma mesa com cadeiras em três lados. O ensaio executou Gazebo Harmonic, SLAM Toolbox por LiDAR, Nav2 Jazzy, Collision Monitor e o último publicador de segurança reais, em contêiner sem rede externa, ROS_DOMAIN_ID=216 e partição Gazebo separada. Não houve movimento na sessão do operador.

A ferramenta de mesa não recebeu poses, inventário ou nomes dos modelos do mundo. O gerador usa posições somente para montar a cena de avaliação. As propostas da mesa vieram de **três respostas reais do Antigravity a três imagens distintas**, com geometria extraída de profundidade registrada e TF. Para preservar isolamento de rede, as respostas foram obtidas no host e reproduzidas no pipeline de percepção, verificando SHA-256 do JPEG exato antes de cada resposta. Essa reprodução não é uma resposta visual inventada, mas também não mede a latência de toda uma missão com inferência online.

A primeira rodada despachou uma RobotAction tipada já selecionada. Uma segunda rodada executou o grafo completo com **“me leve até a mesa”** e interpretação real do Qwen2.5:3b local: 1,154 s, ferramenta navigate_to_landmark com object-1. O roteador binário marcou 1 em 52,72 ms; a interpretação completa não foi reduzida a esse único bit. O contexto vivo e a resposta do parser cruzaram um transporte por arquivos com nonce e hash, mantendo o contêiner de ROS sem rede externa. O resultado tipado voltou ao mesmo LangGraph, que calculou a vaga e despachou a meta; STATUS_SUCCEEDED=4 foi novamente confirmado. Não testa a HMI operada por uma pessoa, SLAM RGB-D/RTAB-Map, todas as mesas ou todos os ambientes. A interpretação visual usa o serviço Antigravity instalado; isso não torna a inferência do provedor totalmente local/offline.

## Falha reproduzida antes da correção

As vistas registradas em x≈0 / 0,659 / 1,267 m produziram os rótulos:

1. mesa;
2. mesa retangular;
3. mesa.

Antes, RGBDMap associava objetos por igualdade literal do rótulo e distância. O mesmo tampo virava dois objetos: mesa com duas evidências e mesa retangular com uma. Nenhum atingia multi_view_supported; a navegação era corretamente recusada, apesar de a superfície estar visível. O verificador real falhou nesse ponto antes de enviar movimento. Dois testes de regressão também falharam: separar sinônimos da mesma mesa e fundir mesas vizinhas pelo mesmo nome.

## Correção aplicada

A correspondência de tampos medidos agora exige proximidade, altura consistente e sobreposição dos polígonos convexos das superfícies RGB-D. Descrições diferentes podem manter a mesma identidade física; rótulos alternativos são preservados em label_aliases, limitado a oito. Tampos próximos mas sem sobreposição não se fundem só porque ambos são chamados mesa. A confirmação semântica continua dependendo de vistas independentes; a associação por si só não confirma o objeto nem acessibilidade.

O cálculo usa pontos medidos, sem vocabulário de nomes do cenário. É uma associação conservadora para mesas, não um sistema universal de identidade de objetos. Erros de profundidade, fragmentos coplanares, mesas encostadas e grandes correções de mapa ainda exigem avaliação. Não se alterou o algoritmo de associação dos demais objetos.

## Evidência da chegada

A primeira captura forneceu 195 pontos horizontais, z≈0,826–0,838 m. A câmera final forneceu 326 pontos do tampo; as imagens inicial e final estão arquivadas.

Após corrigir a identidade:

- Uma mesa, três patches, status multi_view_supported e aliases mesa / mesa retangular.
- ComputePathToPose confirmou uma rota antes de NavigateToPose.
- Meta escolhida pelo código: x=1,8429 m, y=0,0370 m, yaw=-0,0168 rad, no frame noblenara/alfa/map.
- Resultado real: EVENT_NAVIGATION_RESULT, ros_status=4 (STATUS_SUCCEEDED), error_code=0, sem recuperação.
- Odometria final da rodada tipada: aproximadamente x=1,6074 m, y=0,0539 m, yaw=0,0700 rad; da rodada com texto: x=1,6218 m, y=0,0547 m, yaw=0,0719 rad. Não comparar diretamente com a meta sem map→odom: o registro contém essa transformação.
- O Nav2 usa tolerância de posição 0,25 m e orientação 0,20 rad. Não é estacionamento de precisão nem comprovação de encaixe de joelhos sob o tampo. O planejador conserva distância diante da borda medida e considera o footprint completo.
- Suíte final: **351 passed**, dois avisos FastAPI conhecidos; 14 testes focados passaram antes da suíte completa.

A imagem após a chegada mostra a cadeira diante do lado sem cadeira. Nenhuma cadeira/móvel foi removida durante a missão. A fase de levantamento percorreu posições escolhidas pelo operador de teste; não prova exploração autônoma integral.

## Reprodução e arquivos

Ferramentas:

- tools/generate_table_navigation_rig.py: recorta/rearranja modelos de estudo para a bancada; nunca importa essas poses no planejador.
- tools/start_table_navigation_test.sh: inicialização isolada; exige pasta nova e não reinicia a pilha principal. Sintaxe validada; o ensaio desta nota foi iniciado pelos comandos Docker equivalentes, preservados na inspeção sanitizada.
- tools/verify_table_navigation_gazebo.py: --capture-views, obtenção de RGB-D/TF; --execute, reprodução por hash e despacho da ferramenta real.
- tools/infer_table_command.py: interpretação Qwen real, sem importar ROS; contexto e resposta ligados por nonce/hash para o mesmo pedido. O modo --text-command do verificador executa o LangGraph completo e inclui um recuo de montagem do ensaio antes da conversa.
- tools/infer_table_captures.py: envia somente as três imagens ao endpoint local autenticado /vision do consultor instalado. Token vem de arquivo por configuração; não é incluído nas evidências.

Artefatos em nara-sim/evidence/table-navigation-20261113:

- captures.json, view-0/1/2.npz e JPEGs;
- answer-0/1/2.json com respostas reais, hash, pose e latência (~6,56 / 7,11 / 6,87 s);
- table-alias-unit-red.log, table-alias-navigation-red.log e perception-alias-red.json;
- perception-replay.json, arrival-typed-tool.json, arrival.json, text-command-result.json, intent-request/response.json e after-arrival/camera.jpg;
- logs da suíte, do simulador e do Nav2, e manifesto de proveniência.

Uma primeira tentativa com renderização forçada por software sofreu segfault no Ogre2; o log foi conservado. A execução com o dispositivo DRM e sem forçar LIBGL_ALWAYS_SOFTWARE funcionou. Um erro de nome sombreado no próprio verificador também foi conservado e corrigido antes de avaliar o produto. A rodada inicial de texto chamou resume_robot e tentou mover antes de receber o ACK da ponte; o verificador foi corrigido para aguardar a mesma época habilitada, como já faz a API real /api/control/resume. Não se alterou o veto de segurança para contornar essa espera.

## Estado do site e pendências

A correção da identidade das mesas foi carregada no gateway após backup de geometria/SLAM, sem reiniciar Gazebo/Nav2. A cadeira principal permanece parada na origem e com a identidade de mapa anterior. A cena de avaliação isolada não substitui o mundo da HMI.

Ainda faltam: aceite dessa interação pela HMI, variação de móveis/oclusão/disposição, cobertura dos objetos e salas/revisitas, generalização, e missão manual de porta integrada à HMI. O recolhimento supervisionado do braço continua recusado sob o limite de bancada; a chegada à mesa não altera esse resultado.

## Revalidação com margem de 12 cm — 27/11/2026

Na bancada isolada com quatro cadeiras, a primeira execução com a versão atual recusou o destino. A grade LiDAR tinha 5.868 células conhecidas e nenhuma das poses da mesa atendia à margem de 12 cm. O mesmo planejador encontrou três candidatas na grade seguinte, com 26.670 células conhecidas após três vistas de um levantamento conduzido pelo verificador. A grade permaneceu intacta e o ensaio preservou a recusa inicial. A câmera ao final da primeira chegada mostra a cadeira diante do lado livre.

O Antigravity produziu três respostas reais que começavam com uma linha `[4]`, seguida de JSON simples ou cercado por Markdown. O leitor ACP falhava antes de validar o esquema. Agora aceita esse invólucro e exige um único objeto JSON. Nova execução classificou a mesa e sugeriu as quatro cadeiras em cada captura, em 25,895 s, 9,568 s e 10,819 s. O verificador registrou a exclusão das três conversas pela interface instalada. A fusão confirmou a mesa em três vistas e três cadeiras. A quarta continuou como proposta visual. Uma estrutura metálica também apareceu entre as hipóteses visuais e não entrou no mapa de objetos do ensaio.

A bancada reproduziu essas respostas por captura verificada e executou `me leve até a mesa`. O Qwen local escolheu `navigate_to_landmark` para a mesa em 3,77 s. O Nav2 enviou `STATUS_SUCCEEDED` com código de erro zero e meta em (1,846 m, 0,002 m). Um ensaio anterior na mesma bancada, com respostas arquivadas, registrou chegada a 0,247 m da meta, dentro da tolerância atual de 0,25 m. Esse resultado cobre uma disposição de móveis e a execução pelo LangGraph. Faltam estacionamento de precisão, levantamento autônomo a partir da grade incompleta, medição de espaço para joelhos e uso pelo navegador.

Evidências em `nara-sim/evidence/table-margin-20261127`, incluindo `comparison.json`, `final-view/camera.jpg`, `advisor-fixed.log`, `qwen.log`, `live-inference/arrival.json` e hashes da fonte. Suíte com 680 testes aprovados e dois avisos FastAPI. Bancada isolada encerrada.
