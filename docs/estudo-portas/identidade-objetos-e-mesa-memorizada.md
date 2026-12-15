# Identidade de objetos, captura reproduzível e chegada à mesa memorizada

Registro de 14/11/2026, branch `AULO-LLM`, sem commit/push. Continuação da [exploração com progresso válido](exploracao-e-progresso-2026-11-14.md). Nenhum ensaio motor foi executado na sessão principal do operador.

## Problemas e correções verificadas

### Identidade não é o texto de uma classe

A memória da rodada anterior acumulava 13 identidades. Foram reproduzidos dois erros no caminho de produção:

- uma mesa era separada em outra identidade quando o centro da parte visível mudava mais de 0,60 m, mesmo havendo sobreposição dos tampos medidos;
- a mesma superfície era separada porque o VLM alternava entre cadeira, poltrona e sofá.

As regressões falharam antes das correções. A associação de mesas agora usa sobreposição coplanar medida antes do filtro por centroide. Rótulos conflitantes exigem concordância de pontos 3D, não somente caixas sobrepostas: tolerância espacial de 0,08 m e suporte mínimo de 45% de uma vista parcial, com trabalho limitado a 400 pontos por superfície. Isso não certifica a classe. `label_aliases` e `label_conflict` conservam a divergência, também encaminhada ao contexto conversacional. Só aliases realmente observados podem resolver uma referência de destino.

Uma terceira regressão demonstrou a inconsistência durante inferência assíncrona: o SLAM podia corrigir o grafo enquanto a imagem congelada estava sendo analisada. As superfícies antigas eram corrigidas, mas a nova ainda era comparada na pose anterior. Agora os dois lados da comparação usam as âncoras atuais, sem sobrescrever as evidências originais.

O replay **apenas da associação geométrica** dos patches anteriores reduziu 13 identidades a 9. Não foi um novo benchmark de reconhecimento: os pixels de profundidade completos daquela rodada antiga não estavam disponíveis.

### O retângulo visual é uma semente para medir o tampo

`horizontal_patch` deixou de tratar o recorte visual como limite físico da mesa. A partir da altura sugerida pelos pixels horizontais dentro do retângulo, reúne o componente conectado do mesmo plano **realmente medido** na imagem inteira. Não acrescenta pontos ocultos, piso, superfícies desconectadas ou mesas vizinhas só por estarem na mesma altura. Continuam os limites de altura/extensão da aproximação sentada.

A regressão de uma semente parcial passou de uma extensão de apenas 0,585 m para o plano conectado esperado; uma segunda superfície coplanar separada por piso permanece excluída. O replay anterior com três capturas reais continua conservando quatro cadeiras sustentadas e uma mesa, com as cinco projeções esperadas.

### Buscar evidência sem confundir espaço percorrido com objeto conhecido

O ensaio seguinte conservou inicialmente cinco identidades, mas só tinha duas vistas da mesa. A exploração priorizava regiões novas e deixava a confirmação incompleta.

O novo modo `object_inspection` propõe uma vista distinta de objetos já medidos e ainda sem suporte suficiente. Usa IDs, posições e histórico de capturas observados, extrínsecas da câmera, footprint e espaço conhecido livre. Nav2 precisa encontrar uma rota real; sensores e época de missão conservam poder de veto. Há limite de quatro tentativas por objeto. Ao confirmar a chegada, solicita uma captura explícita, mesmo quando a área métrica já tinha sido vista. Portas não substituem essa meta durante a inspeção.

## Arquivo de sensores

Cada nova captura pode guardar `view-N.npz`: RGB original, profundidade em metros, intrínsecas, transformação óptica para mapa, timestamp, pose/âncora, `map_id` e SHA-256 do JPEG enviado ao modelo. A gravação é atômica, não usa pickle e tem quota de 512 MiB por sessão. Ao atingir a quota, mantém os arquivos antigos e informa a falta de espaço de arquivo; a malha tem seu orçamento separado. A resposta visual estruturada também passa a ser associada ao frame.

Testes cobrem NaN/inf, calibração, identidade de sessão/imagem, travessia de caminho inválida, preservação do arquivo existente e quota. Uma indisponibilidade do VLM não elimina a foto nem o pacote RGB-D.

Nesta avaliação foram preservados **21 pacotes**, com **19 análises concluídas**. Dois frames anteriores ficaram pendentes após o encerramento da primeira rodada. Essa representação de cancelamento ainda precisa ser melhorada; não tratá-los como análises concluídas.

## Ensaios reais e resultado de navegação

Todos os movimentos ocorreram em `nara_object_tracks_trial`, sem rede externa, domínio ROS 216 e partição Gazebo própria. O mesmo SLAM RGB-D e mundo foram mantidos entre exploração e chegada; a memória foi carregada e revalidada pelo publicador SLAM. Nenhum inventário/pose de móvel do mundo foi fornecido à autonomia.

| Etapa | Evidência |
| --- | --- |
| Primeira exploração, ~180 s | 2 metas concluídas, 5 análises, 5 identidades; mesa ainda com apenas duas evidências independentes |
| Continuação com inspeção dirigida, 181,4 s | 3 metas concluídas, 2 capturas explícitas de inspeção, 19 análises acumuladas; mesa ganhou suporte multivista |
| Texto pela memória | Qwen2.5:3b local interpretou “me leve até a mesa mais próxima” em 1,969 s na rodada aquecida; intenção ligada ao contexto por nonce/hash no transporte isolado |
| Execução | LangGraph completo → `navigate_to_landmark(object-1)` → geometria do tampo/bay → consulta de rota → `NavigateToPose` real → `STATUS_SUCCEEDED` |
| Verificação final | Imagem real da mesa inspecionada; footprint parado livre na grade SLAM com margem de 0,05 m |

A primeira tentativa do transporte de teste não recebeu a resposta do anfitrião dentro da janela; nenhuma ação foi enviada. O anfitrião passou a aguardar automaticamente o pedido em uma pasta nova. Isso não foi uma recusa do LLM de produção. A execução aquecida acima foi a tentativa efetivamente consumida pelo grafo.

Meta no frame `map`: `(3,2087; -2,0845; 1,5142 rad)`. Pose derivada da odometria e transformação no snapshot de chegada: `(2,9612; -2,0648; 1,3765 rad)`, erro de posição de aproximadamente 0,248 m e de orientação de 0,138 rad, dentro da tolerância Nav2 de 0,25 m/0,20 rad. Um check posterior de TF/grade confirmou espaço para o corpo parado. Atualizações SLAM posteriores podem alterar esses números; isso não mede ajuste fino ao tampo, alcance humano ou espaço sob a mesa para joelhos.

## Limites que permanecem visíveis

- A continuação terminou com **9 identidades**, incluindo fragmentos e rótulos conflitantes. O replay completo de 19 pacotes nas âncoras finais produziu **12**, não uma redução garantida. Ele não reconstrói a ordem histórica dos mapas nem o estado interno dos detectores. A causa da diferença precisa ser isolada; não declarar deduplicação ou cobertura universal resolvida.
- A retomada criou `region-2` sem atravessar uma porta: o fallback de `VisitMemory.resume_pending` procurou uma captura próxima em vez de aproveitar adequadamente a última pose/visita salva. Os eventos têm `kind=localization_resume` e `portal_id=null`. Isso não comprova um novo cômodo e será corrigido separadamente.
- Na continuação houve cancelamentos/reenvios e uma falha classificada; os contadores de despacho não equivalem ao número de metas aceitas/concluídas pelo Nav2. O movimento continua dependente dos sensores; não foi um ensaio de navegação ótima.
- A finalização normal do harness passou a suspender a percepção e aguardar seus workers antes de destruir o nó. A falha inicial de transporte ainda deixou avisos de futures ROS na limpeza; o tratamento desse caminho de erro precisa de revisão.
- A missão manual de porta ainda não tem soltura/recolhimento aceitos sob limite de força. O braço principal permanece desativado. Classificação/revisita de cômodos, cobertura de todos os objetos e diversidade de ambientes continuam pendentes.

## Rastreabilidade e implantação

Artefatos em `nara-sim/evidence/object-tracks-20261114`: vermelho/verde, `association/`, `frozen-session/`, `sensor-provenance.json`, replays registrados, duas explorações, `table-arrival-2/arrival.json`, `camera-final.jpg`, `footprint-check.json`, respostas reais e backup SQLite do RTAB-Map. Scripts: `replay_surface_association.py`, `replay_registered_captures.py`, `verify_remembered_table_gazebo.py`.

Suíte final: **385 testes aprovados**, dois avisos conhecidos FastAPI. Gateway atualizado somente após parada/backup; Gazebo/Nav2 principais preservados. A HMI continuou no mapa `3b11cc8de1704aa686acf4bfc4c621e3`, parada na origem, sem importar os objetos de teste. Nenhuma senha padrão, mensagem externa, commit ou push foi criado.
