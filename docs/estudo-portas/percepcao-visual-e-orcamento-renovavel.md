# Batentes, caixas e orçamento de novas vistas — 14/11/2026

## Resultado observado

O navegador da HMI principal mostrou, sobre o vídeo real da simulação, um batente com vão medido, outro com abertura incerta e uma única hipótese localizada de caixa de papelão. A verificação bloqueou requisições de atuação e manteve as consultas do mapa e das câmeras. Registro e imagem: `nara-sim/evidence/rolling-view-budget-20261114/live-preview-browser.json` e `live-preview-hmi.png`.

A sessão preservou a identidade de mapa `3b11cc8de1704aa686acf4bfc4c621e3` e a pose de odometria `(9,907; 0,457; -0,238)`. O SLAM pode continuar otimizando as coordenadas do mapa; preservar a sessão não congela sua estimativa. A parada permaneceu ativa. Gazebo, Nav2 e a ponte de segurança conservaram seus horários de início.

## Causas e correções

1. **Batente não é abertura confirmada.** Dois lados podem ser medidos mesmo quando vidro, folha ou oclusão impedem comprovar a passagem. Esses contornos passam pela saída `door_candidates`, separados das passagens abertas. O rótulo é “abertura incerta”; não gera autorização de travessia nem evento de mudança de cômodo. Pares sem suporte métrico continuam ocultos. A medição de 1,65m é uma estimativa do vão, não uma classe ou certeza semântica.
2. **Classe ausente no detector.** O YOLOX instalado usa COCO80, sem classe de caixa de papelão. O consultor visual já havia proposto a caixa em capturas reais; uma superfície RGB-D segmentada verifica sua localização. A apresentação aceita uma vista como `label?`, sem promover a classe a verdade ou destino confirmado. Não foram treinados novos pesos YOLO e não há alegação de reconhecimento universal.
3. **Contornos antigos indevidamente reativados.** Um objeto localizado podia tornar o overlay válido enquanto a lista de portas ainda continha pixels antigos. Agora cada porta exige sua própria captura compatível ou reprojeção recente. Ter um objeto visível não revalida uma porta desatualizada.
4. **Fragmentos de uma caixa apareciam duas vezes.** Supressão apenas visual escolhe a hipótese com melhor suporte quando categoria, forte sobreposição na imagem e profundidade atual concordam. Não funde IDs ou evidências no mapa. Sobreposição sem profundidade, diferenças de profundidade e objetos separados continuam distintos. A fragmentação de instâncias na memória ainda precisa de trabalho.
5. **Contenção computacional.** Uma bancada Gazebo isolada, já terminada sem missão aprovada, continuava consumindo recursos. Ela foi encerrada. Depois disso, seis leituras do detector ficaram entre 0,21s e 1,07s de idade, com os dois contornos disponíveis. Isso é uma amostra local, não garantia de prazo em qualquer carga. Não se ampliou o TTL para mascarar o atraso.

## Exploração: remover limite vitalício de vistas

O contador de inspeções por visita era usado como limite permanente de doze pedidos. `ViewRequestBudget` passa a reservar até doze pedidos por região numa janela móvel de 300s, com limite global de 64 reservas e proteção de concorrência. Uma fila que recusa admissão devolve a reserva. Trabalho já admitido, ainda que expire ou falhe depois, consome o orçamento para não provocar tempestade de retries.

Permanece necessário deslocamento de 0,6m ou rotação de 0,5rad; após as três primeiras vistas, a inspeção pede pelo menos 0,5m² estimados de nova visibilidade. Conservados cooldown de 12s, um trabalhador, fila de quatro e TTL de 45s. A telemetria expõe reservas, saldo e prazo de renovação. Reset limpa reservas sem reutilizar tokens antigos.

Uma regressão demonstra a 13ª vista inédita após expirar a janela, com imagem/profundidade/calibração e mudança de visibilidade. Não basta alterar um contador. Ainda assim, visibilidade 2D não prova que todos os objetos foram vistos, nem que o cômodo foi corretamente classificado. A nova política elimina uma causa de congelamento; não é uma demonstração de exploração completa.

## Validação e implantação

- Duas novas regressões de apresentação: **2 falharam / 26 passaram** antes da correção. Na suíte final: **520 aprovados**, dois avisos conhecidos de depreciação FastAPI. Log: `rolling-view-budget-20261114/tests-final.log`.
- Testes cobrem renovação/concorrência/reembolso do orçamento, contorno desatualizado, duplicação visual, profundidades distintas e ausência de suporte. Não substituem ensaio físico ou validação em outros ambientes.
- Navegador ao vivo conferiu duas polylines, uma caixa e as três imagens carregadas, sem erros JavaScript e sem requisições de atuação. A pergunta sobre sensores foi respondida no teste cognitivo, também sem movimento.
- Backup via `/api/mapping/save` confirmou `slam_backup=done` antes de cada recarga. Gateway recriado com imagem, entrada, usuário, rede e montagens preservados; consultor recarregado na primeira atualização. A primeira renomeação encontrou a remoção automática ainda em andamento; aguardou-se a liberação do nome e o candidato foi iniciado. O procedimento posterior verifica essa conclusão explicitamente.
- A recarga **não instalou** na pilha principal as novas configurações de navegação fina, suavizador ou atuação assistida validadas apenas na bancada. O braço continua desativado. Não foi feita reposição da cadeira nem reinício de mundo/mapa.

![Dois contornos separados e hipótese de caixa na HMI](../../nara-sim/evidence/rolling-view-budget-20261114/live-preview-hmi.png)

## Pendências

Cobertura integral, associação persistente de instâncias, revisitas, reconhecimento de outros tipos de batente e navegação completa pela porta continuam sem validação geral. A hipótese visual não substitui espaço livre medido, planejamento e veto determinístico. AULO-LLM, sem commit ou push nesta rodada.
