# Confirmações separadas para a assistência à porta

Registro de 14/11/2026, branch `AULO-LLM`, sem commit/push. Complementa [a soltura mecânica supervisionada](soltura-e-recolhimento-supervisionados.md). Evidências em `nara-sim/evidence/manual-consent-20261114`.

## Contrato implementado

`ManualPullSession` vincula uma operação ao dono da conversa, porta observada, mapa, frame, geração, época de movimento e token de navegação. O modelo recebe somente as escolhas permitidas para a etapa. O identificador da operação e sua revisão são capturados **antes** da inferência; a execução revalida esses dados e os sensores atuais depois da resposta.

1. Confirmação da pegada: a pessoa afirma que segura o puxador. Código exige contato e força recentes e estáveis. A afirmação não substitui os sensores.
2. Pergunta separada: o sistema apresenta a distância limitada e pergunta se pode puxar.
3. Autorização: uma resposta atual, para essa revisão da operação, consome o consentimento uma única vez.
4. Tração: supervisor verifica força, torque, pegada, alinhamento, abertura e deslocamento. Retorna uma solicitação limitada de velocidade; não publica motores.
5. Finalização: novo trecho fica impedido até medir separação, braço recolhido e base parada. A liberação não é uma ferramenta disponível ao LLM.

Parada, troca de mapa/missão, deslocamento enquanto se responde, expiração, resposta atrasada e perda de sensores invalidam a operação. Corrigida uma lacuna: se o sensor ficou indisponível e depois voltou, uma amostra nova não pode revalidar o consentimento antigo. O supervisor retém a interrupção.

## Limite semântico encontrado e correção

O JSON Schema garante a forma da resposta, não que ela signifique o que a pessoa quis dizer. Um corpus real do Qwen chegou a interpretar “Você conseguiria puxar?” como `authorize_pull`. Essa rodada de 12/13 foi preservada em `qwen-described-schema.json`; não deve ser apresentada como comportamento aprovado.

Além do veto de negação já existente, perguntas com pontuação interrogativa, hipóteses/condicionais e citações passaram a exigir confirmação direta para pegada/tração. Esse veto conservador não escolhe movimentos nem substitui a interpretação pelo modelo. Também pode recusar uma pergunta cortês que a pessoa pretendia como permissão. Não prova consentimento semântico para toda frase, idioma ou erro de digitação.

Cinco regressões exercitam o LangGraph real, forçando um falso positivo sintaticamente válido do modelo; todas falharam antes da correção (`question-red.log`) e passaram depois. O corpus local final foi **17/17**, com latência de 103–250 ms neste conjunto e hardware. É um conjunto conhecido de desenvolvimento, sem avaliação cega ou garantia universal. A suíte completa terminou com **419 testes aprovados**, dois avisos FastAPI conhecidos (`tests-guarded.log`).

O histórico de até dez mensagens e a pergunta atual são enviados como contexto. Permissões antigas não são reaproveitadas. A prioridade determinística de parada permanece independente da inferência.

## Ensaio físico simulado com diálogo

Contêiner sem rede, ROS_DOMAIN_ID=216, partição própria; a sessão principal não recebe comandos de teste. A NARA exportada, rodas, ocupante articulada, dedos e sensores movem uma folha passiva. A montagem inicial é configuração explícita de bancada, não aproximação derivada da câmera.

Um retransmissor no host consulta o Qwen local, sem publicadores ROS. A requisição/resposta é vinculada por nonce e hash do contexto. Duas falas da pessoa são **roteirizadas pelo teste**: confirmação de pegada e autorização do trecho. Não se trata de diálogo humano pela HMI.

| Medida da rodada final | Resultado |
| --- | --- |
| Velocidade solicitada antes de cada confirmação | 0 / 0 m/s |
| Deslocamento da cadeira | 0,25044 m |
| Abertura ao concluir a tração | 0,24446 m |
| Abertura depois de recolher | 0,30958 m |
| Pico no punho durante a tração | 2,93872 N |
| Pico durante soltura/recolhimento | 7,84542 N |
| Deslocamento durante recolhimento | 0,00080 m |
| Tempo de tração / total até recolher | 9,00 / 146,03 s |

Saída do contêiner 0, separação e recolhimento medidos, sem violação retida. A revisão conferiu 2.458 amostras detalhadas. Os limites 8 N / 2 Nm são critérios desta bancada; não constituem limites clínicos. Houve uma primeira falha por atraso no retorno enquanto o diálogo carregava; a atualização foi transferida para o callback de força, independente da inferência. Essa falha permanece em `physical.log`.

A rodada física precede o último veto de perguntas. O fonte posterior foi validado pela suíte e pelo corpus; o ensaio mecânico não foi repetido após esse veto. `review.json` distingue esses escopos e registra hashes das fontes finais, mundo e imagem Docker. Os artefatos `physical-2.*` conservam a repetição anterior aprovada.

## O que ainda falta

A HMI principal não instancia esse adaptador de tração. Chegar ao puxador pelo Nav2 não cria pegada nem consentimento automaticamente. Ainda faltam o adaptador de sensores/atuadores e sua integração ao último publicador, a missão completa observação → aproximação → pegada → diálogo → abertura → soltura → nova medição → travessia e variações de geometria/aparência. O ensaio usa o controlador isolado de bancada, não uma liberação da ponte de segurança principal. Braço permanece desativado na operação principal.

## Cadeira ausente na janela Gazebo

O operador relatou que o mundo aparecia sem a NARA. A entidade `noblenara/alfa` (647) existia no servidor, com malhas, ocupante, pose e sensores. A captura da janela confirmava sua ausência visual; `/gui/move_to` respondia positivamente, mas o log de renderização dizia que o alvo não existia. Portanto, a resposta booleana desse serviço sozinha não comprova enquadramento.

Foi reiniciado **apenas o processo GUI** e reconectado à mesma partição `nara`. A cadeira voltou a ser desenhada; captura final `gui/2026-11-14T13:13:38.469458844.png` registra a correção e o enquadramento. Não se estabeleceu a causa raiz da perda de atualização da cena; eventual recorrência exige investigar a entrega de entidades criadas depois da inicialização da GUI.

Servidor principal preservado, entidade 647 na mesma pose `(0, 0, 0,0098)`, mapa `3b11cc8de1704aa686acf4bfc4c621e3`, SLAM continuado, parada ativa e exploração inativa. Ajustar a câmera gráfica não movimenta a cadeira.
