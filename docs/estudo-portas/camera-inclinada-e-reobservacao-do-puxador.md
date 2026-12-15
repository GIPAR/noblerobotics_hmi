# Câmera inclinada e reobservação do puxador — 14/11/2026

## Resultado e limite desta rodada

Foi adicionada uma montagem inclinável por configuração e foram corrigidas falhas de geometria e de contexto visual em imagens de porta inclinadas. O replay com respostas reais do consultor recuperou uma observação omitida e reuniu duas vistas consistentes. **As rodadas físicas 28–30 não completaram a aproximação final nem a pegada.** A rodada 30 alcançou duas metas de observação; a terceira foi cancelada por falta de progresso. O braço da sessão principal continua desativado.

## Montagem real da câmera na simulação

`camera_pitch` é um argumento do Xacro e dos launches `noblenara` e `sim_all`. Um elo fixo de montagem aplica a inclinação ao sensor físico e à cadeia de TF. Zero conserva a extrínseca original; a bancada configura altura de 1,60 m e pitch positivo de 0,60 rad para olhar para baixo. Não se altera artificialmente a profundidade nem se oculta a ocupante: a nova imagem mostra efetivamente sua cabeça e o piso.

O script isolado aceita `NARA_NAVIGATION_CAMERA_PITCH`; o valor padrão permanece zero. A sessão principal não foi reiniciada ou inclinada. Este é um parâmetro de calibração do equipamento, não conhecimento de um ambiente específico. A calibração do mecanismo de estudo não equivale a uma montagem validada na cadeira física.

## Resolver a referência depois da navegação

`resolve_handle_reference` busca exatamente um ID no snapshot atual, verifica frame/localização, idade semântica, geometria finita e pelo menos três vistas. Não reutiliza o ponto guardado antes de a base se mover. Copia a evidência e identifica explicitamente `current_snapshot_map`.

Se a posição já está no grafo otimizado, sua âncora canônica precisa usar a pose desse mesmo snapshot. Anexar a pose antiga da âncora a esse ponto reaplicaria a correção. `handle_position_in_graph` atualiza a referência uma vez com mudanças posteriores; ausência do nó exigido ou valores inválidos recusa a consulta.

A aproximação da HMI resolve a referência antes de despachar. O verificador de bancada a resolve novamente após o Nav2, e o verificador de pegada consulta o grafo atual e interrompe se o alvo mudar durante a execução. Isso **não significa que a sequência inteira de pegada esteja instalada na HMI**. Os novos registros incluem pacote de profundidade usado pelo exame, hash e contadores separados de aproximação, fechamento e manutenção.

## Por que a primeira imagem inclinada falhou

A imagem 28 mostrava a porta e o puxador, mas o recorte incluía partes do piso. A antiga PCA tentava ajustar um plano a toda a região. Um segundo filtro tentava localizar uma barra inteira numa faixa quase constante de profundidade, hipótese inadequada para uma câmera inclinada.

Correções em `nara_closed_doors.py`:

- Quando a PCA global é inconsistente, um RANSAC limitado busca um plano vertical com suporte majoritário efetivamente medido. Faz 96 amostragens sobre até 512 pontos, exige pelo menos 55% de suporte e refina o plano. Conserva limites de tamanho/altura; não declara que a superfície seja vidro ou folha. Uma pequena parte vertical num recorte dominado por chão não é aceita.
- O puxador usa componentes conectadas por continuidade local de profundidade, em vez de uma só profundidade absoluta. Ainda exige pixels suficientes, relevo corroborado nos contornos, dimensão limitada e uma única componente admissível. Duas barras na mesma caixa, plano liso inclinado e profundidade ausente continuam sendo recusados.
- O recorte de detalhe é guiado pela componente métrica. A primeira caixa aproximada do modelo não vira posição de pegada. O pacote inclinado real está em `tests/fixtures/tilted_door_packet.npz`, com origem e hash arquivados.

O detalhe corrigido da imagem 28 foi enviado de fato ao Antigravity instalado. Ele respondeu `pull_handle`; o replay retornou uma única vista com suporte métrico. Nenhum movimento foi feito por esse replay. Em 50 repetições dessa geometria congelada, mediana de 40,43 ms e P95 de 58,49 ms, sem incluir o modelo, ROS ou garantia de tempo real.

## Usar o histórico sem carregar pixels antigos

Uma porta já observada pode ser omitida pelo modelo em outro ângulo. A memória agora conserva um contorno 3D da superfície observada. `reprojection_candidates` projeta contorno e pontos do puxador no pacote novo, corrigidos no grafo atual, e exige nova profundidade concordante. O resultado é apenas uma região para consultar, não nova confirmação visual.

`augment_door_proposals` não sobrescreve uma porta da resposta atual, inclusive se ela foi descrita como aberta. A confirmação do detalhe permanece no mesmo limite de duas consultas; abstenção, orçamento esgotado ou caixa visual que não cobre a componente não renova a hipótese. Uma negativa explícita elimina a hipótese de puxador. Sessões restauradas sem reobservação ou interpretações expiradas não geram esses recortes.

A consulta de detalhe pode receber **duas imagens da mesma captura**: contexto geral primeiro, detalhe depois. O schema continua sendo fixo e as caixas retornadas referem-se exclusivamente ao detalhe. Cada JPEG e o tamanho combinado são limitados; arquivos, comandos, ferramentas externas e atuação seguem indisponíveis ao consultor. Não se adiciona um prompt livre fornecido pelo cliente.

Comparação real sobre o mesmo detalhe da imagem 29:

| Entrada | Resposta do consultor | Resultado do replay |
|---|---|---|
| Apenas detalhe | `other` | Hipótese de puxador removida, sem forçar positivo |
| Contexto + mesmo detalhe | `pull_handle` | Segunda vista consistente, com geometria atual |

Esse par é uma evidência localizada, não um benchmark estatístico nem prova de melhora universal. Os dois resultados originais, hashes, recortes e reprojeções foram preservados.

## Rodadas isoladas e validação

| Rodada | Resultado | Escopo |
|---|---|---|
| 28, montagem 0,60 rad | Porta/puxador na imagem; geometria antiga e detalhe reprovados | Serviu de reprodução; nenhuma pegada |
| Replay 28 com novo ajuste | Uma vista localizada e resposta visual real positiva | Não é nova navegação ou atuação |
| 29 | Duas metas de inspeção alcançadas, terceiro cancelado por 30 s sem progresso; só uma vista confirmada no fluxo original | Não concluiu a missão |
| Replay 29 com reprojeção/contexto | Duas vistas consistentes | Mesmo pacote registrado, não robô em movimento |
| 30, pipeline novo | Duas metas alcançadas, duas vistas; terceira meta cancelada por 30 s sem progresso | Nenhuma aproximação final/pegada/tração |

**543 testes aprovados**, dois avisos conhecidos de depreciação FastAPI. Há regressões vermelhas preservadas para montagem, referência atual, suporte inclinado, reprojeção e falso positivo de caixa sem sobreposição. Testes de transporte do consultor conferem restrição de tarefa e limites do par de imagens. Não se inferiu sucesso físico de uma suíte verde.

As bancadas foram encerradas. Gateway e consultor carregaram as correções; a atualização do gateway ocorreu após backup SLAM confirmado e parada explícita, preservando pose de odometria `(9,907; 0,457; −0,238)` e mapa `3b11cc8de1704aa686acf4bfc4c621e3`. Gazebo/Nav2/ponte principal e suas configurações de braço/câmera não foram reiniciados. A HMI foi verificada com vídeo real: dois contornos distintos, uma hipótese de caixa e três imagens carregadas; a pergunta sobre sensores não envia atuação.

Evidências: `nara-sim/evidence/visible-grip-20261114/`, com logs, pacotes, fontes congeladas, hashes, recarga e imagem da HMI. O ledger de sessões próprias do consultor foi verificado com zero exclusões pendentes no momento da auditoria; isso não é garantia sobre retenção remota. Nenhum peso YOLO novo foi treinado.

## Próximos passos

Diagnosticar o terceiro deslocamento de inspeção usando trajetória, feedback e localização; não aumentar o prazo apenas para esconder a falta de progresso. Validar a chegada sob a nova montagem, conferir a superfície inteira necessária aos dedos e só então aproximar/fechar com feedback. A sequência automática de inspeção continua ligada à bancada; ainda falta integrá-la à missão da HMI. Consentimento de pegada e autorização de tração separados, soltura/recolhimento, abertura medida e travessia continuam pendentes, assim como cobertura de todos os objetos e revisitas. AULO-LLM, sem commit/push; ProjectZero suspenso.
