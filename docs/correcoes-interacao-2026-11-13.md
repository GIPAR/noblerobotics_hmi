# Correções de interação e percepção — 13/11/2026

Branch AULO-LLM. Site: http://localhost:8000/operacao. Nenhum commit/push nesta rodada. ProjectZero suspenso a pedido do usuário.

## Falhas reproduzidas e mudanças

A captura real com dois batentes retornava zero porque a perspectiva produzia pilares com alturas muito diferentes. O detector passou a admitir essa diferença mantendo exigências de alinhamento, lintel conectado e medição RGB-D. A captura e o servidor atualizado reconheceram dois vãos de aproximadamente 1,68 m, com contorno azul. É um detector calibrado para este cenário; não comprova detecção universal de portas fechadas.

A recusa antiga do assistente contaminava o roteamento 0/1 e a interpretação. O roteador agora classifica a mensagem atual; o intérprete recebe dez mensagens como contexto citado e o estado pendente. Usa chamadas nativas tipadas, com recuperação por schema se não vier uma ferramenta completa. O schema limita formato e argumentos, mas não garante interpretação correta; testes reais também foram usados. Foram avaliados formatos que falharam e não foram escolhidos como caminho principal. A seleção de ferramenta nunca substitui a segurança do executor.

A missão de corredor observava portas somente entre metas. Agora também observa durante a movimentação Nav2 para não perder vistas transitórias. O prazo global passou a 390 s; watchdog de progresso e parada permanecem ativos. Não houve ensaio completo da terceira porta com a cadeira nesta rodada.

O mapa salvo bloqueava metas após reinício do gateway enquanto aguardava relocalização. A continuidade agora admite sessão antes localizada quando um único publisher ROS mantém GID, relógio e três âncoras coerentes. Publisher diferente ou coordenadas inconsistentes continuam exigindo correspondência do SLAM. Houve falhas intermediárias no tratamento de MessageInfo: Jazzy usa dicionário e omite GID; a correção usa o grafo ROS para obter o endpoint. Runtime final apresentou sensores recentes e `slam_match_observed`.

O ID da conversa permanece na mesma aba após reload e é eliminado ao sair da conta. O histórico backend ainda é RAM: reiniciar o gateway o apaga. O navegador não envia transcrições antigas como autoridade.

## Voz

O microfone ativa explicitamente conversa contínua. Após silêncio, volta a escutar; durante TTS, pausa a captura para evitar eco/comando próprio. Clique novamente para encerrar. Erros de permissão/dispositivo interrompem o modo e exibem recuperação. Não foi validado microfone real: os ensaios usam eventos de reconhecimento sintéticos. O reconhecimento depende do suporte e das permissões do navegador.

## Evidências

Em `nara-sim/evidence/door-regression-20261113`:

- `tests.log`: 191 testes ROS/backend e 51 ferramentas aprovados.
- `contextual-commands.json`: Qwen real, 13/13, com recusas históricas e portas sintéticas; sem criar nó ROS ou atuar. Corpus pequeno, não demonstra entendimento de qualquer frase.
- `live-door-frame.npz`: captura RGB-D que reproduziu o erro dos batentes; `runtime-map.json`: estado da sessão.
- `voice-browser.json`, `voice-desktop.png`, `voice-mobile.png`: duas falas, interrupção, mesmo ID após reload; sem movimento.
- `snapshot-before.json` / `snapshot-after.json`: 10.954 pontos; mediana de 12 chamadas caiu de 22,72 para 3,94 ms, pontos idênticos.
- `performance-final.json`: duas câmeras, amostra de 8,4 s: frontal 14,09 fps; secundária 21,94 fps; pausas de 375/380 ms; gateway 96,3% de um núcleo. A frontal é configurada a 15 Hz. Variações entre amostras não isolam causalidade da otimização.

Comandos: `bash tools/verify_cognitive_tests.sh`; `node tools/test_speech_service.cjs`; `node tools/check_voice_conversation.cjs`; `node tools/check_live_detection_camera.cjs`; `npm run build --prefix frontend`. O corpus real pode ser executado com `python3 tools/check_contextual_commands.py` em ambiente com Pydantic/Ollama; ele não despacha movimento.

## Próximos critérios de aceite

Missão completa até a terceira porta com confirmação de travessia; exploração com cobertura medida e revisitas justificadas; objetos localizados e cômodos identificados com evidências; YOLO validado em outros ambientes; voz real; redução de pausas e CPU. Ainda não há evidência para declarar o objetivo global concluído ou aceleração de 50 vezes.
