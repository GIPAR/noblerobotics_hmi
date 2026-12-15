# Aviso de chegada ao puxador na própria conversa

Registro de 14/11/2026 na branch `AULO-LLM`, sem commit/push. Continuação da [aproximação visual pelo Nav2](puxador-observado-e-aproximacao-nav2.md).

## Comportamento implementado

Quando a aproximação pedida na conversa termina, o assistente pode informar o resultado sem receber outra pergunta. O aviso é produzido a partir do resultado da missão, da identidade de mapa/época/token e da pose atual. Também exige odometria recente e velocidades medidas compatíveis com uma base parada. O LLM não decide se houve chegada.

A mensagem distingue **chegada à posição de aproximação** de alcance, pegada ou autorização para puxar. O aviso não cria `ManualPullSession`, não movimenta o braço, não publica velocidades e não autoriza tração. Sucesso Nav2 sem pose concordante, outro token, parada/reset ou falha gera interrupção, nunca “pronta para puxar”. Uma operação invalidada não volta a ser válida só porque um snapshot posterior parece correto.

`ManualDoorDialogues.completion_notice()` associa o aviso a um ID de operação e à conversa que pediu a aproximação. A leitura repetida é idempotente. Se a chegada anterior ficou inválida, uma nova mensagem de interrupção substitui a alegação de estado atual. `NaraAgentSystem.assistance_events()` consulta o resultado sem inferência nem comandos de movimento.

`POST /api/chat/events` recebe o identificador opaco da conversa, com o mesmo contrato de escopo do chat. Retorna somente avisos dessa conversa; não usa o broadcast global de mensagens. Esse escopo é uma associação por identificador aleatório do navegador, não uma nova autenticação de identidade humana ou mecanismo de autorização motora.

## Histórico e HMI

`ConversationMemory.notice()` acrescenta a observação factual como uma mensagem da assistente, sem inventar uma fala do usuário. O próximo turno recebe esse contexto. O histórico continua limitado e nunca fornece consentimento de movimento.

O chat consulta avisos sem sobrepor requisições: uma consulta, prazo de 5 s, intervalo de 1 s após terminar. Se o gateway ficar indisponível, a conversa permanece utilizável e o cliente tenta novamente. Fechar o chat encerra a consulta. Resultados atrasados depois de desmontagem ou troca de conversa são descartados.

IDs recebidos ficam em um conjunto limitado a 64 itens por conversa para evitar duplicação ao fechar/reabrir o assistente. O logout elimina o identificador e o cursor da conversa. Se `sessionStorage` estiver bloqueado, um identificador estável em memória conserva o contexto até o logout. Não se usa `localStorage` para compartilhar a conversa entre abas.

O aviso entra no mesmo histórico visual e passa pelo TTS já existente. Não há novo painel, alteração de layout, cor, login ou seleção panorâmica. Caso o navegador não disponibilize fala, o resultado continua visível em texto.

## Evidência e limites

Suíte completa: **472 testes aprovados**, dois avisos FastAPI conhecidos. Os testes de HTTP usam o endpoint FastAPI real e verificam entrega por conversa, ausência de broadcast, idempotência, histórico sem fala falsa, falha de pose/token/mapa e base ainda em movimento ou odometria antiga. Os sensores e resultados Nav2 nesses testes são fixtures; não representam ensaios físicos de cada falha.

`node tools/test_assistant_events.cjs` executa o cliente TypeScript real, verificando escopo da conversa, deduplicação, repetição após indisponibilidade, leitura sem sobreposição, fechamento/remontagem, logout e armazenamento bloqueado. O teste transpila para ES2022, como o cliente publicado; uma primeira execução de teste com alvo ES5 falhou ao converter um `Set`, e foi corrigido o ambiente do teste.

`node tools/test_speech_service.cjs` passou nos testes existentes de fala, múltiplas frases e supressão de eco. Isso verifica a lógica com APIs de navegador substituídas, não uma conversa falada com microfone real.

O build TypeScript/Vite passou, mantendo o aviso conhecido de tamanho de chunks. `check_assistance_notice_ui.cjs` abriu a HMI publicada em desktop e celular. Usou o resultado **gravado do ensaio real de aproximação** e interceptou chat/eventos; confirmou que o aviso aparece sem nova pergunta e não duplica ao reabrir o chat. Nenhum movimento, abertura de porta ou inferência foi solicitado nesse teste de navegador. Não é uma missão de robô executada pela interface.

Artefatos em `nara-sim/evidence/handle-navigation-20261114`:

- `tests-arrival-events-final.log`: suíte final;
- `build-arrival-events-final.log`: build;
- `arrival-notice-ui.json`, `browser-arrival-notice.log`, `arrival-notice-desktop.png`, `arrival-notice-mobile.png`: HMI com transporte interceptado;
- `events-runtime.json`: sondagem somente de leitura do gateway atualizado;
- `events-reload-backup.json`: backup de mapa/SLAM confirmado antes da substituição do gateway.

## Estado operacional

Somente o gateway foi substituído. O substituto foi criado antes de parar o anterior, com a mesma imagem, configuração e montagens, sem imprimir credenciais. O contêiner anterior tinha remoção automática; houve uma pequena demora até liberar o nome, então a renomeação foi repetida após confirmar seu estado. A simulação, o Nav2 e a ponte de segurança permaneceram ativos.

Após a atualização: mapa `3b11cc8de1704aa686acf4bfc4c621e3`, localização `slam_session_continued`, uma região, pose `(0,0,0)`, parada ativa, navegação e exploração inativas. A sondagem sem missão retornou `events=[]`. A configuração de aproximação fina e o braço continuam restritos à bancada isolada: não foram ativados no Nav2 principal.

## Pendências do objetivo completo

O aviso de chegada não resolve a ligação física entre a chegada e a pegada. A pose final precisa passar novamente pela verificação de alcance e de uma trajetória do braço livre no espaço observado. Uma verificação geométrica preliminar com a pose gravada sugeriu que a folga vertical de 25 cm usada na bancada pode não ser alcançável em toda pose aceita pelo Nav2; essa avaliação é replay planar, sem TF novo, e não autoriza reduzir a folga ou mover o braço. É necessário validar o perfil com margem e realimentação.

Aproximação fina, pegada/tração/soltura e notificação possuem evidências separadas. A missão completa pela HMI, a abertura medida sem encoder da folha de teste e a travessia após reobservar o vão permanecem pendentes. Mapeamento completo de objetos/cômodos, revisitas e generalização também continuam no objetivo; não foram declarados concluídos por esta etapa.
