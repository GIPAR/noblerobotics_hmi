# Consulta contextual da porta selecionada — 14/11/2026

## Problema e resultado do replay

Uma captura real do teste curto37 foi descrita pelo consultor como divisória envidraçada com puxadores, mas retornou `doors=[]`. Sem proposta de porta, a etapa de detalhe não era chamada, apesar de o alvo já ter sido localizado. Acrescentou-se uma consulta focada que pode responder **porta, outra estrutura ou incerto**, sem tomar a hipótese anterior como resposta.

Na mesma imagem congelada, o consultor real reconheceu a porta de vidro e depois o puxador. Isso ainda não bastava: o armazenamento geométrico recusava a caixa retangular, que incluía parede coplanar fora da região observada. Foi corrigida a seleção dos pontos pela região em perspectiva. Com as mesmas respostas visuais, verificadas por SHA-256, o replay passou a armazenar **uma vista metricamente sustentada**. Não houve nova captura, navegação, pegada ou comprovação de três vistas nesse replay.

## Evidência que motivou a mudança

Fonte: pacoteRGB-D255,0s do teste curto37, com imagem, profundidade axial, calibração, TF e captura originais. Na imagem, a região projetada contém a esquadria; o avatar ocupa grande parte da foto geral. Uma descrição textual positiva não foi convertida por código em detecção de porta.

A projeção do contorno3D já observado apresentou cerca de90,84% de concordância das amostras válidas de profundidade com o plano anterior, dentro de8cm. Essa concordância é suficiente para propor **onde perguntar**, mas não identifica o material, mecanismo, puxador ou estado da passagem. A função de suporte genérico recusou a caixa mais larga; um diagnóstico de PCA com pontos restritos à região encontrou plano vertical com98,35% de inliers. Isso separou falha de enquadramento/seleção da ausência de pixels úteis do puxador.

O modelo respondeu, em duas chamadas novas sobre a mesma captura:

- consulta da região: `candidate=door`, hipótese visual de porta de vidro deslizante, estado fechado;
- detalhe: `candidate=pull_handle`, caixa visual do puxador.

Tempos observados:6,28s e5,75s. São duas observações de latência, não garantia de resposta futura. A foto geral e sua resposta original foram congeladas, não refeitas para favorecer a comparação. Esse modo adiciona consultas quando a cena geral omite a porta; não se afirma redução de latência total nessa versão.

## Contrato de imagem e consultor

`VisualDoorRegion` é um contrato Pydantic separado, sem campos de ação. Contém candidato, caixa, estado, mecanismo e descrição. Somente candidato `door` pode ter caixa; `other` e `uncertain` exigem caixa nula e estado/mecanismo desconhecidos. Coordenadas precisam ser ordenadas e finitas dentro da imagem. Campos de movimento, distância ou velocidade são rejeitados.

O endpoint local mantém tarefas fixas: `scene`, `door_handle`, `door_region`. A nova tarefa pode receber a foto geral da mesma captura como contexto e o recorte como segunda imagem. A caixa se refere **sempre à segunda imagem**. O prompt é fixo no servidor; dados enviados pelo cliente não podem substituí-lo. JPEG, resolução, tamanho de cada imagem e do par continuam limitados. Não são expostos arquivos, web, ROS ou atuadores ao consultor. A exclusão permanece limitada às sessões próprias, sem promessa sobre retenção remota do fornecedor.

A consulta pergunta se há porta/esquadria/vão ou outra estrutura; não presume que todo recorte contenha porta. O mecanismo só pode ser hipotetizado por evidência visual. Mesmo um estado visual “fechado/aberto” não autoriza movimento nem confirma que o depth corresponda ao vidro.

## Proposta de região por profundidade atual

`ClosedDoorObservations.region_candidates` exige explicitamente mapa localizado, ID observado escolhido e frame correspondente. Projeta o contorno3D salvo no pacote atual, usando a correção da âncora de captura e o grafo disponível. Todos os cantos devem estar à frente da câmera; o recorte precisa de pelo menos16pixels em cada dimensão.

Dentro da caixa são amostrados pixels a cada4passos. Exige pelo menos40 amostras de profundidade válidas, com pelo menos40% das amostras disponíveis no intervalo0,25–8m, e pelo menos70% delas concordando com o plano anterior dentro de8cm. Esses são critérios de **proposta de consulta**, não uma avaliação de passagem ou precisão global. A hipótese também pode partir de uma região salva depois de relocalização; não recupera por isso a validade semântica antiga.

O resultado contém caixa, ID, fração de concordância, número de amostras e polígono projetado. Não contém `handle_bbox`, estado, passagem livre ou contagem multivista. Gerar essa proposta não modifica a observação antiga nem seus timestamps. Um plano pode pertencer à parede ou ser observado através do vidro; só uma resposta visual nova pode fornecer a hipótese semântica.

## Integração na percepção da missão

Na captura vinculada a uma aproximação, quando a análise geral retorna lista de portas vazia, o módulo solicita no máximo uma classificação da região selecionada e corroborada por depth. Se não houver região válida ou a localização estiver pendente, não faz a consulta. Uma proposta atual de porta, inclusive aberta, não é substituída pelo alvo antigo.

`inspect_door_region` recorta a imagem com uma margem limitada, envia contexto/detalhe e transforma a caixa normalizada para os pixels da câmera original. Não muda intrínsecos, inventa resolução ou cria coordenadas globais pelo texto. A caixa nova precisa ter centro dentro da região escolhida. A resposta é armazenada como evidência, junto de hashes e coordenadas do recorte.

Uma porta visual positiva segue para a etapa existente de detalhe do puxador e para os mesmos testes métricos. Resposta `other` ou porta visualmente aberta revoga o puxador ativo escolhido, sem mover a porta no mapa, renovar a semântica ou declarar vão livre. A rejeição registra timestamp para impedir que uma inferência antiga retome a hipótese. `uncertain` não é promovido a positiva; timeout/JSON inválido também não geram confirmação. Somente uma classificação validada pode produzir uma contradição: uma resposta malformada não é aproveitada parcialmente.

A checagem de token/época/geração/mapa da missão ocorre antes e depois da consulta e no armazenamento, como na integração assíncrona anterior. A proposta é vinculada ao mesmo ID; não cria uma porta vizinha para completar a missão.

## Restrição de perspectiva na medição

Caixas2D retangulares de uma porta oblíqua incluem pixels fora de seu contorno. Se esses pixels estiverem na parede coplanar, o ajuste pode abranger uma superfície muito maior e ultrapassar o limite de dimensão, mesmo quando o puxador tem suporte métrico.

`surface_support` aceita opcionalmente um `support_polygon` proveniente da projeção da região3D já observada. Valida finitude, forma, convexidade e tamanho. Amostra somente pixels dentro **da caixa visual atual e do polígono**, excluindo a parede externa. Não adiciona pontos invisíveis, não estende a região para encontrar resultado positivo e não troca depth antigo por novo.

Continuam os limites anteriores de plano vertical, inliers, largura0,45–3m e altura≥0,7m. O puxador continua exigindo protrusão conectada na profundidade atual; uma única imagem conta como uma vista. No replay corrigido, o suporte plano teve extensão2,456×1,663m. Isso é a extensão do **suporte observado**, não medida certificada da folha ou do vão da porta. `depth_is_door_surface=false` e `traversable=false` continuam explícitos.

O polígono é guardado junto do bbox daquela observação e só reutilizado nas verificações de mesma pose já existentes, sempre com depth corrente. Novas poses usam nova projeção. Nenhuma cor, nome de modelo ou coordenada do mundo Gazebo é usada pelo algoritmo.

![Região projetada, hipótese visual e profundidade](../../nara-sim/evidence/targeted-door-region-20261114/regiao-perspectiva.png)

Figura PNG/PDF independente, derivada da captura real arquivada. Contorno ciano mostra região anterior projetada; amarelo, caixa nova visual; magenta, caixa do puxador. A faixa excluída é seleção de amostragem, não preenchimento de dados.

## Regressões e comparação reproduzível

O teste no adaptador real mostrou a sequência antiga chamar apenas `scene`; após a mudança, chamou `scene→door_region→door_handle` no caso de omissão e região válida. As respostas negativas/ambíguas não viram positivas; não se sobrescreve uma observação atual aberta nem se consulta mapa não localizado.

A segunda regressão usa profundidade e calibração reais em fixture: o puxador tinha suporte, mas o armazenamento não mudava de `view-5` para a confirmação corrente. Antes da correção do polígono, ficou vermelho. Depois passou, mantendo exatamente uma vista e os limites geométricos originais. O replay `replay_geometry_fixed.py` confere os hashes das mesmas duas requisições antes de reutilizar suas respostas; não chama o modelo novamente.

O primeiro replay de consulta real inicializou o relógio de recebimento apenas para avaliar o algoritmo fora da sessão. Isso não significa sensor recente em operação. O replay final preserva o recebimento original e usa explicitamente um relógio relativo receipt+1s. Ambos substituem checagem de missão porque não há ROS/ação em curso; os testes próprios de missão cobrem esse contrato. Não se mistura um replay de classificação com validação de TTL/consentimento ao vivo.

A suite e resultados terminais constam da evidência desta rodada. A validação física nova usa38, sessão de rede isolada, e não reinicia/movimenta o operador. Uma rodada ou replay não comprova detecção universal nem a abertura integral.

## Evidência e pendências

Diretório: `nara-sim/evidence/targeted-door-region-20261114`:

- `mapping-red.log`, `perspective-red.log`, logs verdes e suite;
- pacote original referenciado por hash, propostas/respostas reais de região/detalhe, replay antes/depois;
- `probe_region.py`, `probe_positive.py`, fixtureRGB-D e metadados;
- figura PNG/PDF, fontes com SHA-256 e resultados da bancada38.

Ainda é necessário verificar renovação consistente em movimento, posição de aproximação alcançável, referência na chegada e observabilidade dos dedos. Missão integralHMI de pegada/confirmação/tração separadas, abertura, soltura/recolhimento, nova medição e travessia permanece no objetivo. Também continuam cobertura/revisitas de objetos e classificação de salas. Sem novo treinoYOLO; AULO-LLM, sem commit/push; ProjectZero suspenso.
