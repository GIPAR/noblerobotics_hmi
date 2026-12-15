# Inspeção ativa e prazo de confirmação Nav2 — 14/11/2026

## Resultado

A rodada anterior foi progresso: mudança de código, 623 testes, replay real e gateway carregado. Esta rodada testou a inspeção focada durante deslocamentos reais no Gazebo isolado. O ensaio 41 falhou na confirmação da Action; o ensaio 42, com prazo corrigido, concluiu três deslocamentos de inspeção, mas perdeu suporte geométrico do puxador nas vistas laterais. **Ambos terminaram `passed:false`; não houve aproximação final, pegada ou tração.**

## Confirmação de Action

No ensaio 41 o navegador iniciou a meta às 1794699767.4245, informou timeout de FollowPath às .4902, abortou às .5011 e o controlador registrou recebimento às .5031. Os parâmetros reais `default_server_timeout` e `default_cancel_timeout` eram 20 ms. O estado abortado do navegador, portanto, não provou término da ação interna; o verificador parou o robô e a bancada foi encerrada. Não interpretar esse episódio como obstáculo ou falha do VLM.

O launch agora explicita 500 ms para ambos os prazos. São limites de confirmação/cancelamento de RPC, não tolerâncias geométricas, prazo dos sensores ou autorização para continuar após veto. A [documentação oficial do Nav2 Jazzy](https://docs.nav2.org/jazzy/configuration_and_development/configuration_guide/core_servers/configuring_bt_navigator/) define esses parâmetros em milissegundos e o padrão de 20 ms. Leitura da bancada 42 confirmou 500 ms. A suíte posterior manteve 623 testes aprovados/dois avisos. As três ações de inspeção chegaram sem aquele timeout.

O launch alterado **não foi reaplicado ao Nav2 principal** nesta rodada: o gateway mantém a inspeção focada já implantada, e Nav2/Gazebo/safety principais permaneceram rodando. Não afirmar que a falha de confirmação esteja impossível ou que toda ação filha seja automaticamente encerrada quando o navegador aborta; o atraso observado expôs uma condição que merece cobertura específica do transporte/cancelamento.

## Percepção após deslocamento

Na rodada 42, as três primeiras capturas acumularam 1/2/3 vistas do puxador, mas com paralaxe máxima de apenas 0,036 rad. A primeira translação do sensor foi concluída; nas capturas 3 e 4 o VLM marcou um puxador na borda do recorte, fora da caixa visual atribuída à porta. A verificação métrica dessas caixas também não encontrou suporte válido. Na captura 5 o modelo respondeu que o recorte não continha puxador.

Investigação offline das mesmas profundidades:

- Ampliar a caixa visual até o contorno medido não recuperou um componente pequeno de puxador.
- Os componentes salientes encontrados tinham aproximadamente 1,34–1,44 m de extensão vertical: eram incompatíveis com o componente de puxador esperado pelo detector; não foram promovidos a pegada.
- Projetar diretamente a posição de uma captura anterior nas posteriores mostrou diferenças de profundidade de cerca de 14 cm. Essa comparação simples não aplica a correção entre grafos e não prova sozinha deriva de SLAM ou oclusão. Ela é diagnóstica, não fonte de coordenadas de atuação.
- As poses finais das inspeções ficaram a cerca de 22–25 cm das metas, dentro da tolerância normal do Nav2. O enquadramento planejado não foi idêntico ao alcançado. Isso precisa entrar na escolha/validação da próxima vista, sem inventar suporte ou aumentar a validade de fotos antigas.

A separação das consultas evitou o inventário geral depois da descoberta inicial. Entretanto, cada captura completa ainda levou cerca de 25–27 s nesta rodada, incluindo outros estágios. Não se comprovou melhoria da missão integrada apenas pela redução do número de chamadas.

## Artefatos e sequência de trabalho

`nara-sim/evidence/focused-door-inference-20261114/physical-41` e `physical-42`: imagens RGB-D, respostas reais, poses e grafos SLAM, navegação, resumos e logs. `probe-border*`, `probe-geometry.log` e `probe-projection.log`: hipóteses offline, incluindo resultados negativos. `tests-nav-timeout.log`: 623 testes. `source-nav-timeout.json`: hash do launch exercido. Ambas as bancadas encerradas; nenhuma movimentação principal.

Próximo: preservar e testar o enquadramento atingido durante a inspeção, diferenciar perda de enquadramento de saliência conectada ao batente e validar uma representação métrica estável do puxador. Ainda falta integrar esse comportamento à inspeção autônoma da HMI, além de completar consentimento, pegada, tração, soltura e travessia. O inventário/cobertura de ambientes e a chegada à mesa continuam no objetivo completo, com evidências próprias e limites registrados no índice.
