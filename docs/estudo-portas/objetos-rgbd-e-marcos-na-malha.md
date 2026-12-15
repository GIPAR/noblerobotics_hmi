# Objetos por RGB-D, identidade multivista e marcos na malha

Registro de 14/11/2026 (Bahia), AULO-LLM, sem commit/push. Continuação da [chegada à mesa](mesa-sensores-e-chegada-nav2.md). A sessão principal não foi movimentada.

## Problema reproduzido e resultado

As três imagens reais da mesa continham quatro cadeiras descritas pelo Antigravity, mas o pipeline anterior só aceitava propostas VLM de mesas com plano horizontal e as propostas do detector. O replay completo produziu uma mesa com suporte multivista e apenas uma cadeira do detector, sem suporte suficiente. Isso era perda de informação observada, não ausência de cadeiras.

O verificador tools/check_object_grounding_replay.py falhou com **1 cadeira / 0 sustentadas** antes da mudança. Depois, as mesmas três capturas e respostas reais produziram **1 mesa e 4 cadeiras distintas**, todas com três vistas independentes. Uma tentativa intermediária fragmentou a cadeira parcialmente encoberta em dois objetos; o registro intermediário foi preservado.

É uma prova de replay de três capturas reais já arquivadas, não uma exploração nova, um ensaio cego ou recall universal. Não se consultou o inventário do cenário para localizar objetos; o número quatro serve apenas como expectativa de avaliação dessa cena.

## Como funciona

O VLM continua propondo classe e caixa na imagem. O módulo nara_object_grounding.instance_patch recebe RGB, profundidade registrada, intrínsecas, TF e caixa da mesma captura:

1. Segmenta a aparência dentro da caixa usando GrabCut, com resolução de segmentação limitada a 192 pixels no maior lado e três iterações.
2. Projeta os pixels válidos usando a profundidade e o TF da captura; descarta piso baixo, dados inválidos, regiões incompatíveis e pontos majoritariamente dentro do footprint da própria cadeira.
3. Exige separação de profundidade na borda da região segmentada. Cor/textura por si só numa parede não cria objeto 3D.
4. Retém até 180 pontos medidos por patch e quatro patches por objeto; mantém limites visíveis, suporte da borda e fonte. Não preenche geometria oculta nem cria malha fechada do móvel.
5. Concilia vistas parciais por sobreposição dos limites medidos em cada eixo, com margem de associação de 5 cm. Nomes como cadeira / cadeira azul / chair mantêm aliases quando a geometria corresponde. Essa normalização não substitui o classificador visual.
6. Só o mecanismo existente de evidências em vistas independentes promove a hipótese a multi_view_supported. Repetir a mesma imagem ou segmentar uma caixa não confirma a classe.

Fonte primária do algoritmo: [documentação oficial do GrabCut no OpenCV](https://docs.opencv.org/4.x/d8/d83/tutorial_py_grabcut.html). Ela descreve segmentação inicializada por retângulo e a possibilidade de erros de primeiro plano/fundo. A corroboração métrica e os critérios de admissão acima são implementação deste projeto, não propriedades garantidas pelo GrabCut.

Amostra exploratória inicial, não benchmark geral: ~3–13 ms por caixa de cadeira nessas imagens. Isso mede o protótipo de segmentação/extração, não toda a inferência VLM nem o tempo completo de resposta do robô. As respostas Antigravity originais demoraram ~6,6–7,1 s e são reutilizadas no replay; nenhuma chamada visual nova foi necessária nesta rodada.

## Vistas parciais e correções do SLAM

A cadeira parcialmente encoberta mostrou uma perna em uma vista e encosto/assento em outra. Comparar só centroides ou volume total de interseção fragmentava sua identidade. A correspondência agora exige suporte por eixo entre regiões medidas, evitando unir duas cadeiras que estejam lado a lado sem sobreposição. Isso ainda pode falhar com móveis encostados, oclusão forte ou segmentação ruim; não é rastreamento universal de instâncias.

Cada patch conserva âncora SLAM e pose de captura. Na associação posterior, geometria antiga é lida no frame corrigido antes da comparação; a evidência original não é sobrescrita. Tampos medidos recebem a mesma consideração na associação. Teste de rotação/translação do mapa preserva a identidade, e a projeção das marcações usa âncoras atuais.

## Exibição no site

A câmera ao vivo passa a combinar propostas do detector com superfícies já sustentadas por múltiplas vistas. A cada projeção, compara os pontos guardados com a **profundidade atual**:

- objeto encoberto por outra superfície próxima não recebe marcação através do obstáculo;
- dado antigo, fora da câmera, sem suporte de profundidade ou durante relocalização não é exibido como marcação atual;
- caixa do detector e projeção do mesmo objeto são deduplicadas;
- os rótulos continuam com interrogação: geometria corroborada não prova a classe semântica.

A malha RGB-D já existente ganhou marcos amarelos para os objetos sustentados e para os locais observados. Não foi substituída pelo cenário do Gazebo. Os pontos ficam acima das superfícies observadas; o marco de local conserva linha vertical alta. Os nomes têm tamanho de tela estável, limite de dez rótulos simultâneos e supressão de sobreposição. O ponto selecionado tem prioridade, evitando repetir o flood de nomes relatado anteriormente.

Apontar para uma bolinha mostra a descrição. Com foco no visor, setas esquerda/direita percorrem os marcos; os controles anteriores de deslocar/girar/zoom permanecem. A descrição conserva incerteza e contagem de vistas; a sala pode continuar “Local em investigação”. Os dados originais de pontos ficam persistidos, mas não são repetidos em toda resposta compacta de telemetria. A versão visual inclui a identidade da sessão, para não reutilizar malha antiga apenas porque o número de versão coincide depois de reset.

## Validação desta rodada

- **361 testes aprovados**, dois avisos FastAPI preexistentes.
- Casos de geometria: parede uniforme, parede inclinada com textura, chão, NaN, alteração da cor, próprio footprint, caixa sem profundidade no centro, partes complementares, móveis vizinhos, dados antigos, oclusão, deslocamento da câmera, aliases e correção SLAM.
- Snapshot compacto não apaga os pontos usados na persistência/projeção.
- Replay real: quatro cadeiras e uma mesa sustentadas; projeção final de cinco objetos com o quadro RGB-D exato.
- Build frontend aprovado, aviso conhecido do tamanho do chunk Three.js.
- Navegador desktop/celular: cinco caixas na câmera; seis marcos na malha, incluindo local; descrição pelo teclado; limpeza ao trocar sessão mantendo o mesmo número de versão; fechamento sem erros JavaScript. As respostas foram injetadas com os artefatos reais de replay; não é confirmação de detecção de cinco objetos na posição atual da cadeira principal.
- Verificação da HMI principal com duas câmeras e consulta de sensores passou, sem comandos de movimento.
- Um erro de permissão ao salvar a captura de navegador veio do diretório de evidências criado como root pelo contêiner. Corrigido somente o proprietário desse diretório de ensaio; o primeiro log foi preservado.

Estado final do servidor: mapa f1e6ab9508bf49289e17ca2cbfbe20e5 localizado por slam_match_observed, cadeira parada em 0/0/0, câmera/detecção recentes. Há zero objetos semânticos na posição atual do corredor; os cinco objetos do teste pertencem ao replay isolado e não foram inseridos artificialmente no mapa principal.

Evidências em nara-sim/evidence/object-grounding-20261114: before/replay.json, after/replay.json (etapa intermediária), partial-views/replay.json, visualization/replay.json, projected.json, annotated.jpg, surface.json, capturas desktop/celular, browser.json, logs e proveniência da fonte. Imagens e respostas originais: table-navigation-20261113.

## Malha e marcos da mesma sessão — 27/11/2026

O visor agora usa `GET /api/mapping/surface.json?annotations=true`. A resposta inclui a identidade do mapa, as faces e os marcos da mesma sessão. Se um reset trocar o mapa durante a montagem da resposta, a leitura é descartada e o visor tenta novamente na próxima consulta. Uma sessão nova limpa a seleção mesmo quando a versão das faces se repete. Os pontos de cada evidência do objeto ficam no arquivo do mapeamento.

Objetos com apoio de várias vistas ou revisão humana aparecem na visualização padrão. O controle **Mostrar hipóteses** revela propostas que têm evidência RGB-D, com marca azul, interrogação e descrição de incerteza. Objetos rejeitados, sem superfície medida ou em outro frame ficam fora. Os marcos facilitam inspecionar as detecções que precisam de mais vistas. As superfícies ainda têm lacunas e alguns objetos ocultos podem não constar na cena.

O endpoint foi testado com o arquivo de duas vistas do Gazebo e as detecções da rodada da mesa. A resposta continha 7.250 faces, um marco de sala, uma mesa e três cadeiras com suporte em várias vistas, mais uma cadeira como hipótese. O navegador verificou o filtro, seleção por teclado e reset com versão de geometria repetida, em desktop e celular, com a resposta congelada. O teste usou as capturas arquivadas. Suíte de código com 681 testes aprovados e dois avisos, e build do frontend concluído. Artefatos em `nara-sim/evidence/table-margin-20261127`.

## Limitações e trabalho restante

Este método confirma **suporte geométrico**, não uma fonte semântica independente. O mesmo VLM pode repetir uma classe errada em três vistas. Um detector treinado, avaliação em conjunto rotulado e uma segmentação mais robusta continuam necessários. Não foi treinado YOLO nesta rodada nem demonstrada detecção de todo e qualquer objeto.

A admissão é conservadora: caixas que tocam a borda, objetos sem contraste suficiente, vidro, superfícies finas, partes do objeto muito encobertas ou erros de profundidade podem ser recusados. A margem de associação não é margem de segurança para navegação. Assento/joelhos, passagem segura e distâncias continuam sob geometria/controladores específicos.

Ainda faltam cobertura ativa de novas vistas, classificação/revisita de cômodos em ensaio completo, testes com diversidade e a missão manual de porta integrada à HMI. O recolhimento físico do braço continua sem aceite sob o limite de bancada; os novos marcos não alteram esse resultado.
