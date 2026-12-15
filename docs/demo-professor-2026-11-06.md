# Demonstração NARA — 6 de novembro de 2026

Acesso: http://localhost:8000/operacao . Atualize a página; libere o controle explicitamente antes de movimentar a simulação.

## Entregue nesta sessão
- Qwen local: roteamento binário 0/1, seguido de ferramenta tipada. Não é uma implementação do Jev; não há garantia de compreender qualquer frase.
- Histórico: últimas 10 mensagens enviadas ao interpretador/consultor; 20 mensagens completas por sessão no backend e até 40 na interface. Memória em RAM, não persiste após reinício; conversa identificada por aba.
- Porta ambígua: guarda a intenção pendente e as opções observadas. Respostas como “a esquerda” completam a solicitação; mudança de pose, expiração ou parada invalidam a referência.
- Percepção distingue batente e vão medido. O contorno do batente é desenhado aberto embaixo. Interface aceita classe de folha de porta, mas ainda não existe treinamento generalista validado de porta fechada.
- Meta semântica usa uma pose observada e livre no mapa. Desvio preserva o destino original e exige resposta afirmativa; nunca inventa coordenadas pelo LLM.
- Consultor Antigravity instalado: Gemini 3.8 Flash Low, login existente, sem ferramentas de atuação. Chamadas reais responderam em 6,18–15,11 s; chat HTTP da HMI em 8,62 s. Contexto do nome do usuário confirmado. Não é uma conversa instantânea.

## Validação e limites
232 testes passaram (184 simulação/backend + 48 ferramentas). Teste de navegador verificou controles e histórico com comandos interceptados; não movimentou a cadeira. Fontes: nara-sim/evidence/meeting-final-2026-11-06 e evidências anteriores da interação.

Travessia completa, desvio de obstáculo e navegação por nome estão implementados, com testes unitários, mas **não foram revalidados fisicamente no Gazebo nesta sessão**. O detector não funciona comprovadamente em qualquer ambiente. A inferência de locais ainda depende de evidência suficiente e de mapa localizado.

A limpeza automática foi corrigida: o seletor de conversas agora espera estar pronto antes de receber o UUID por colagem atômica. Oito conversas de teste próprias tiveram exclusão confirmada; nenhum chat externo foi selecionado. Falhas/JSON inválido também agendam limpeza. Isso confirma remoção pelo seletor, não expurgo dos dados no provedor. Registro de propriedade em `/run/user/1000/nara-advisor/owned-sessions.jsonl`.

A câmera permanece em MJPEG ao vivo, com marcações SVG independentes e apenas contorno do batente (sem retângulo verde interno). Ocultamos marcações que já não correspondem à pose de captura; isso não é rastreamento óptico contínuo. Medição local por 12,2 s: frontal 10,16 fps, secundária 21,38 fps; CPU do gateway 92,5% de um núcleo, requisições de detecção mediana 1,99 ms. Ainda ocorreram intervalos de até 398 ms na frontal; não apresentar como vídeo sem atrasos.

Qwen real passou em 13/13 expectativas de seleção/negação/parada com portas sintéticas. Esse teste comprova decisões esperadas na amostra, não generalização nem toda resposta factual. O teste de largura sem dados ainda expôs uma afirmação não fundamentada, que precisa entrar no próximo corpus de avaliação.

A missão de corredor até a Nª porta foi adicionada ao grafo, com escolha de lado e contagem espacial. Os testes usam navegação simulada em código; ainda não foi validada uma trajetória completa desta missão no Gazebo. O detector de batentes mostrado no museu usa OpenCV + RGB-D; não chamar isso de YOLO universal.

## Roteiro para a reunião
1. Mostrar câmera e contorno do batente/vão.
2. Perguntar “Quem é você?”; explicar latência do consultor externo.
3. Com duas aberturas recentes: “atravesse a porta”, depois “a esquerda”. Mostrar pergunta de desambiguação e estado Nav2; não anunciar conclusão antes do retorno real.
4. Demonstrar um movimento métrico curto em área livre; parada sempre tem prioridade.
5. Apresentar o desvio e navegação semântica como próximos ensaios integrados, acompanhados dos testes unitários.

## Pesquisa ProjectZero
Job nara-door-dialogue-20261106 executado; artefatos locais preservados em nara-sim/evidence/door-dialogue-research. Resultado **parcial**: etapa espacial interrompida por reinício; relatório da etapa de eficiência rejeitado por inconsistência de IDs/evidência. Não afirmar validação integral da pesquisa.

Fontes de código examinadas: intent2Motion (intenção pendente), ingress (desambiguação de candidatos), FnCTOD (histórico), antoinezambelli/forge (janela de contexto), bob-ros2/bob_llm (contratos de ferramentas), microduck_ros2 (nomes para poses). Nenhum foi instalado como dependência; reaproveitados conceitos compatíveis com o sistema existente.

Referências primárias complementares: https://clararobot.github.io/ ; https://docs.ollama.com/faq ; https://antigravity.google/docs/cli/headless/ ; https://antigravity.google/docs/cli/commands/resume .


Atualização ProjectZero: job `nara-responsive-autonomy-20261106` em andamento; etapa streaming preservada com falha de validação de citação, etapa de missões em pesquisa. Fontes coletadas não equivalem a implementação concluída.
