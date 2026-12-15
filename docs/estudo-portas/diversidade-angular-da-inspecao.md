# Diversidade angular da inspeção — 14/11/2026

O ensaio 43 concluiu cinco metas Nav2 de inspeção, mas a memória ativa do puxador evoluiu de 1 para 2, 0, 0, 1 e 1 vistas. A resposta visual da terceira captura classificou a região como outra estrutura; isso revogou a confirmação ativa. Esse veto não deve ser removido para forçar uma aproximação.

A seleção de vistas apresentava um problema independente: exigia paralaxe apenas em relação à posição atual, enquanto as posições antigas eram verificadas só pela distância. Assim, podia voltar ao mesmo raio de uma foto anterior, apenas mais perto ou mais longe. Um teste sequencial de duas seleções reproduziu uma candidata com paralaxe zero em relação à vista inicial.

`inspection_candidates` agora exige pelo menos 0,20 rad de separação angular em relação a todas as origens ópticas observadas, além dos requisitos anteriores de distância, enquadramento, projeção livre da cadeira e verificação de rota pelo Nav2. A telemetria inclui `min_observed_parallax_rad`. Não usa identidade ou geometria do mundo Gazebo como conhecimento.

## Evidência

- `nara-sim/evidence/handle-view-arrival-20261114/red.log`: regressão falhou por retornar um ângulo já observado (0 rad).
- `tests.log`: 626 testes passaram, dois avisos FastAPI.
- `probe.py`: no ensaio 43, chegadas ficaram aproximadamente 22–25 cm das metas de inspeção; o enquadramento ideal proposto não é a imagem realmente capturada. As tolerâncias gerais Nav2 não foram alteradas nesta correção.
- `physical-44`: interrupção da infraestrutura de relay antes de uma observação válida, `passed:false`. Não mede a eficácia da alteração.
- `physical-45`: rodada isolada iniciada com os processos de teste independentes da sessão interativa. Resultado pendente ao criar este documento.

## Limites

A função de seleção de vistas está exercitada na bancada; sua integração automática à HMI ainda está pendente. A HMI solicita nova observação quando falta suporte, mas não executa esse ciclo completo de mudança de ponto de vista. Não afirmar que o sucesso de uma seleção unitária resolve a missão de aproximação, pegada, tração e travessia.

A classificação negativa do modelo, o prazo de validade das observações, a associação entre vistas e o enquadramento na chegada continuam precisando de evidência integrada. Nenhum movimento foi realizado na sessão principal nesta rodada.

## Isolamento da tarefa visual

No ensaio 43, o detector COCO produziu `toilet` sobre a própria ocupante em capturas destinadas ao puxador. Além do custo, essas propostas eram enviadas ao armazenamento de objetos. `_perception_detect` agora ignora o inventário em capturas `requested_door_handle` e com `jamb_target_region`, registrando `detector_scope=skipped_door_detail`. A observação RGB-D, a classificação da porta e a medição do puxador continuam. Capturas de levantamento do ambiente permanecem com detector.

`detector-red.log` registra o teste antes da correção; `tests-final.log` registra 627 testes aprovados e dois avisos. Isso elimina essa fonte de inventário fora de escopo, não resolve todos os falsos positivos ou o reconhecimento da própria cadeira nas capturas normais.

O ensaio 45 terminou sem observação útil: primeira consulta retornou HTTP 503; o log do consultor registrou JSONDecodeError. Nenhuma meta de inspeção foi testada nessa rodada. A rodada 46 foi iniciada com a mesma seleção angular e a inspeção sem detector de inventário, usando os modelos reais. As falhas anteriores não foram apagadas.

## Rodada 46 e seleção contextual

A rodada 46 obteve três vistas do mesmo puxador (1→2→3), com duas metas de inspeção concluídas. As duas candidatas selecionadas tiveram paralaxe mínima de aproximadamente 0,350 rad contra vistas anteriores. Não comprova causalidade exclusiva, pois modelo e SLAM são variáveis, mas confirma o percurso com a nova seleção e observações reais.

A missão completa terminou `passed:false` na conversa, antes da aproximação final: depois de listar uma única porta, a resposta “A primeira porta que você acabou de listar.” voltou a pedir escolha. O replay isolado do Qwen mostrou `side=left` e ausência de `option`; o código rejeitou o lado sem evidência textual. A resposta correta deve preservar o ordinal, não inferir um lado da lista.

O schema de `cross_door` agora exige explicitamente `option` (número ou null), além de `side` e `reference_text`. Prompt e exemplo distinguem ordinal de lado. Não foi acrescentado um reconhecimento de frase pronta que execute movimento. No replay com o mesmo contexto, Qwen retornou `side=unspecified, option=1` e o ID observado foi resolvido. Nove casos reais adicionais passaram, com latências de aproximadamente 0,22–0,77 s; sem ROS ou movimento. O primeiro replay após a alteração levou 1,12 s. Isso não prova compreensão universal.

Evidências: `physical-46/perception/dialogue.json`, `intent-red.log`, `intent-replay.json`, `intent-cases.json`, `tests-intent.log` (628 testes, dois avisos). O arquivo de replay registra a saída posterior; a saída bruta anterior foi observada no terminal e o comportamento anterior está preservado no diálogo da rodada 46.

A aproximação final, pegada e tração continuam sem validação nesta rodada. A descrição visual variou até chamar a porta deslizante de articulada: o mecanismo não deve ser autorizado com base nesse rótulo sozinho. Nenhuma regra de vidro ou segurança foi relaxada.
