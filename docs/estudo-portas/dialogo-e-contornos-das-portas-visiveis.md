# Diálogo e contornos das portas visíveis — 14/11/2026

## Problema reproduzido

A HMI mostrava dois batentes, mas “ATRAVEsse a porta” e “atravesse a porta da direita” recebiam “Informe a ordem; não vou inventar uma contagem”. “Quantas você ver?” recebia uma descrição VLM sem contagem. As marcações alternavam entre dois contornos e nenhum. Evidência original e capturas posteriores estão em `nara-sim/evidence/visible-door-dialogue-20261114/`.

## Causas e correções

| Camada | Causa confirmada | Correção |
| --- | --- | --- |
| Memória | `VisitMemory.register_doors` rejeitava `opencv_rgbd_edges`, fonte do detector padrão, apesar de o detector já validar profundidade e abertura. | Aceitar a fonte geométrica por bordas; conservar confirmação em observações distintas. Não aceitar caixas VLM como portais. |
| Contexto | O diálogo consultava portais confirmados, enquanto a tela mostrava também batentes métricos com abertura incerta. | `door_camera_view` compartilhado entre HMI e contexto; IDs por associação espacial e ID canônico quando registrado. Candidatos incertos entram no esclarecimento, sem autoridade de travessia. |
| Interpretação | Qwen podia omitir `side` e copiar recusas históricas; escolhia `follow_corridor` sem pedido ordinal. | Seleção restrita ao schema desde o primeiro despacho do caminho físico. `cross_door` exige lado e trecho de referência no schema público. Uma recuperação semântica limitada exclui a ferramenta ordinal quando sua validação falha. Sem catálogo de frases para escolher movimento. |
| Perguntas | Contagem seguia para descrição VLM genérica ou consultor de prosa. | Ferramenta tipada `query_visible_doors`; resposta usa contagem, lados, distâncias e incertezas das observações atuais. Perguntar não encerra a escolha pendente. Consultas de sensores ficam locais; conversação pode usar Antigravity. |
| Visualização | TTL de 1,5 s era menor que alguns intervalos de detecção; reprojeção também expirava cedo. | Reprojeção por até 4 s somente com pacote RGB-D recente e apoio de profundidade nos dois batentes. Movimento muda pixels pela calibração; oclusão, falta de TF/profundidade ou expiração retiram a marcação. IDs React estáveis. |

A distância verbalizada é até o centro dos batentes no plano do mapa, não uma distância comprovada até vidro ou folha. Abertura incerta não vira passagem livre. Folhas fechadas conservam seus IDs de assistência, sem inventar alcance métrico ao vidro. O executor continua exigindo portal confirmado, alinhamento do mapa, largura e espaço livre para a cadeira.

## Validação e limites

- Primeiro reproduzidor: quatro testes falhando nos sintomas específicos; depois verdes.
- Suíte final: **597 testes passaram**, dois avisos de depreciação FastAPI. Build React/TypeScript passou; Vite mantém aviso de bundle grande.
- Qwen local real: **8/8** casos com as duas observações capturadas, incluindo pedido vago, direita explícita, erro “dirieta”, contagem, resposta curta e negação; **13/13** comandos contextuais adicionais. Isso valida os casos executados, não linguagem arbitrária universal.
- O teste do grafo confirma `atravesse` → pergunta com duas opções → `quantas você ver?` → mantém pendência → `a da direita` → ID correto. O executor físico é substituído nesse teste.
- Replay da câmera real da simulação: um vão medido e um batente incerto, reprojetados de forma estável até 3,5 s; ambos descartados com oclusão artificial e aos 4,1 s. Não se usa inventário ou coordenadas do mundo para detectar.
- API carregada: **16/16** amostras consecutivas com dois contornos e IDs estáveis, versus alternância anterior entre dois e nenhum. Navegador: **12/12** amostras com dois contornos; zero erros JavaScript e zero requisições de atuação.
- Consulta HTTP real na versão final: resposta “Vejo 2 entradas/batentes”, esquerda a 2,5 m incerta e direita a 3,1 m. Tempos **1,795 s e 0,912 s**, fonte local Ollama; antes a consulta via consultor levou **16,33 s**. São medições pontuais, não garantia de latência.

## Implantação e estado operacional

Trabalho apenas na `AULO-LLM`, sem commit/push nesta rodada. Backup SLAM antes da recarga: `saved`, `slam_backup=done`. Gateway recarregado para corrigir funcionalidade e novamente após corrigir o custo da consulta. Consultor recarregado com o schema de leitura atualizado. Gazebo, Nav2 e safety bridge preservados. Mesma odometria x=9,907/y=0,457/yaw=-0,238 e mapa `3b11cc8de1704aa686acf4bfc4c621e3`. Cadeira deixada parada; não houve publicação de meta de travessia nesta validação.

A pergunta pelo site foi somente leitura e usou um ID de conversa de teste separado. O reinício do gateway limpa diálogos pendentes em memória; não reutiliza autorização antiga. Atualize a página para carregar o bundle novo e use Liberar controle somente quando for iniciar um teste de movimento.

## Evidência reproduzível

- `tests-final.log`, `build.log`, `real-qwen-dialogue.json`, `contextual-commands.json`.
- `overlay-samples-before.json`, `overlay-samples-after.json`, `browser.json`, `hmi-current.png`.
- `current-camera.npz`, `contour-replay.json`, `reprojected-contours-2s.jpg`.
- `live-count-query.json` (consulta lenta anterior), `live-count-query-final.json` (caminho local).
- `backup-before-deploy.json`, estados antes/depois e `source-final-manifest.json`.
- Intermediários que falharam foram preservados, inclusive `real-qwen-before-schema-first.json` e `real-qwen-before-readonly-tool.json`.

```bash
bash tools/verify_cognitive_tests.sh
npm run build --prefix frontend
```

`tools/check_visible_door_dialogue.py` e `tools/replay_visible_door_scene.py` avaliam o modelo e a percepção sem cliente de atuação. O replay reutiliza um quadro gravado: não substitui teste com câmera em movimento.

## Ainda pendente

A travessia física completa da porta escolhida precisa ser reproduzida e diagnosticada com o resultado do Nav2. Não foi declarada concluída. Ainda é necessário validar o rastreamento com movimento, deriva SLAM, múltiplas esquadrias, alterações de aparência e oclusões reais. YOLO generalista, exploração com cobertura e mapa semântico completo permanecem trabalhos separados. ProjectZero continuou suspenso conforme orientação atual.
