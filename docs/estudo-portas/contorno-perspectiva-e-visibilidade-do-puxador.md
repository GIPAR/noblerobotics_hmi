# Contorno em perspectiva e referência visual do puxador

Atualização de 14/11/2026, branch AULO-LLM, sem commit/push. Evidências em `nara-sim/evidence/handle-support-20261114/`. Complementa [a consulta contextual da porta selecionada](consulta-contextual-da-porta-selecionada.md) e [a correção do diálogo dos batentes](dialogo-e-contornos-das-portas-visiveis.md).

## Falha reproduzida e correção

No quadro RGB-D289,0 do ensaio curto anterior, o modelo visual identificava uma barra, mas `handle_support` recusava o recorte. A caixa visual abrangia 1012 pixels de profundidade válida; o flood-fill os unia numa superfície, misturando parte do plano e do puxador. A ausência de suporte métrico foi preservada como recusa, sem fingir que a classificação visual bastava.

A etapa `handle_candidates` ajustava o plano sobre a caixa retangular inteira, ignorando o `support_polygon` em perspectiva que o armazenamento da porta já utilizava. A caixa incluía parede/piso fora da região selecionada; o suporte do plano falhava e não surgia um candidato geométrico para o recorte visual.

Com o mesmo polígono no ajuste do plano e nos pixels elegíveis, surgiu um único relevo, com 346 pixels, extensão vertical observada de 0,318 m e horizontal de 0,078 m. A função `handle_support` original aceitou sua caixa mais precisa. Seus limites de conectividade, relevo, tamanho e ambiguidade foram mantidos. O candidato não vira puxador por geometria: serve para selecionar uma nova consulta visual.

`refine_handles` e o rastreamento de um puxador previamente observado agora propagam `support_polygon`. A nova consulta real ao Antigravity instalado recebeu o contexto e o recorte calculados dessa mesma captura, classificou `pull_handle` em 6,79 s e permitiu armazenar uma vista métrica. Isso é uma inferência nova sobre uma imagem arquivada, não uma nova captura nem prova multivista.

![Caixa visual ampla no quadro original](../../nara-sim/evidence/handle-support-20261114/handle-box.jpg)

![Novo recorte guiado pelo relevo medido](../../nara-sim/evidence/handle-support-20261114/focused-crop.jpg)

## Visibilidade quando a análise é lenta

O ensaio39 conseguiu reunir três vistas e realizar duas navegações de inspeção. A diversidade final registrada foi de 0,645 m de baseline e 0,271 rad de paralaxe. Mesmo assim, o diálogo não encontrou a porta: sua resposta visual chegara depois do prazo de 20 s usado para exibir a hipótese fechada.

`projected_preview` agora pode tornar uma hipótese visual anterior disponível para conversa somente quando um pacote RGB-D atual, com menos de 2 s, corrobora a região projetada. Reutiliza os testes existentes de concordância com o plano (ao menos70% dentro de8cm), localização, frame e recorte mínimo. A validade semântica continua limitada a120s; restauração, sem nova interpretação válida, não recupera essa autoridade. O método não modifica timestamps semânticos, histórico do puxador ou contagem de vistas. A mesma lista alimenta HMI e diálogo.

A referência não fornece uma distância certificada ao vidro e não autoriza travessia ou pegada. O executor só oferece o fluxo de assistência; a aproximação continua exigindo as evidências métricas próprias. Sem profundidade atual, com oclusão, sem localização ou após expiração, a hipótese não reaparece por mera retenção gráfica.

## Regressões

A suíte passou em **601 testes**, com dois avisos FastAPI. Os novos casos cobrem o quadro real, polígono propagado até refinamento/armazenamento, positivo/negativo/incerto do modelo, uma só vista sem passagem autorizada, profundidade ausente/antiga/incompatível, hipótese expirada mesmo com nova profundidade e estabilidade de ID na reprojeção de folha sem coordenadas publicadas de alcance ao vidro.

A fixture `nara-sim/tests/fixtures/handle_perspective_support.npz` contém um recorte da profundidade original, K com ponto principal transladado e transformação original. Seu JSON registra origem, hash e limites do recorte. Não inclui nomes/poses do simulador como entrada da percepção. Os testes vermelhos estão preservados em `red.log` e `slow-visibility-red.log`.

## Ensaios físicos e problemas da bancada

- Ensaio39: vistas1/2/3/2/3; duas inspeções Nav2 succeeded; diálogo recusou por visibilidade vencida. Não houve aproximação final, pegada ou abertura.
- Retomada inicial: processo ficou na desserialização FastCDR mantendo o GIL, antes de obter a primeira captura. Duas amostras Python e uma nativa foram arquivadas. O relay atingiu seu prazo; SIGTERM não encerrou o processo, que precisou de SIGKILL após conferência de PID/comando. Isso afetou apenas a bancada isolada.
- Comparação com o perfil UDP já usado no projeto: passou da inicialização. A bancada passou a usar esse mesmo perfil por padrão. Essa comparação não prova uma causa única de toda falha DDS.
- A continuação revelou mistura entre posição da porta no mapa e pose de odometria no recentering do operador de teste. Ambos agora usam o mesmo snapshot no frame do mapa. O giro posterior foi vetado por colisão prevista, sem avanço forçado.
- No modo de inspeção por paralaxe, o operador passa a escolher vistas por Nav2 em vez de impor esse giro. Uma ausência transitória de RGB-D/TF na seleção seguinte deixou de ser um assert imediato: o ensaio aguarda até4s por um pacote sincronizado e salva diagnóstico se ele continuar indisponível. Não reutiliza uma imagem antiga nem altera limites de segurança.
- O ensaio40 terminou com `passed:false` em `attempt-40/perception/trial.done.json`. Três metas de inspeção chegaram, mas a última seleção manteve apenas duas vistas válidas do puxador, por idade/diversidade geométrica. Não houve aproximação final, pegada ou tração. Contêiner encerrado; perfil UDP desde o início e cenário/mapa próprios. A seleção ativa de vistas continua pendente.

## Estado da HMI e pendências

O gateway foi recarregado depois dos testes e de backup SLAM concluído, com a cadeira principal parada. Mesma posição e mapa; Gazebo/Nav2/safety bridge principais preservados e braço principal desativado. A HMI continuou mostrando um vão medido e um batente incerto. Arquivos `main-before-deploy.json`, `main-after-deploy.json`, `main-backup.json` e manifests registram a implantação. As alterações posteriores do operador de teste são identificadas no manifest do ensaio40.

Não se declara concluída a sequência percepção → diálogo → aproximação → confirmação humana → pegada → tração → soltura → reobservação → travessia. O resultado da nova rodada ainda precisa ser verificado. Senha, cenário, ocupante, mesa e malha têm evidências de etapas anteriores; a cobertura integral de objetos/ambientes e a missão integrada permanecem partes do objetivo, sem redução de escopo.
