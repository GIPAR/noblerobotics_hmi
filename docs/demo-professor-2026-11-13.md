# Demonstração NARA — 13/11/2026

Acesso: http://localhost:8000 . Login existente. Serviços deixados ativos, movimento parado ao encerrar os testes. Branch AULO-LLM; nenhum commit ou push nesta sessão.

## O que foi verificado agora

- 235 testes automatizados: 187 ROS/backend e 48 ferramentas. Build React aprovado.
- Navegador: login, duas câmeras, resposta real do assistente; regressões de controles, histórico, LangGraph e contorno azul sem retângulo verde. Testes de controles interceptam movimentos; não equivalem a ensaio físico.
- Gazebo real: pedido de 0,80 m percorreu 0,827 m pela odometria. Parada durante um segundo movimento interrompeu após 0,064 m; resposta HTTP local em 3,4 ms. Esse tempo não mede a frenagem mecânica.
- Exploração: 3,766 m percorridos, uma meta Nav2 concluída (STATUS_SUCCEEDED), segunda meta cancelada ao finalizar o ensaio. VLM em estado ready, com observação real. Não comprova cobertura integral do museu.
- Qwen local: 7/7 exemplos da amostra de corredor/intenção. Não comprova execução da terceira porta nem generalização a qualquer frase.
- Antigravity instalado e consultor local ativos. Resposta conversacional observada em cerca de 13 s, distinta do interpretador de comandos local. Duas conversas próprias encerradas tiveram exclusão registrada; não há alegação de expurgo no provedor.

## Correções desta sessão

O seletor exigia folga radial de 1,15 m, rejeitando corredores que comportam o footprint da cadeira. Agora aceita a trajetória alinhada; erosão, verificação poligonal e Nav2 permanecem. Um corredor de 1,60 m passa no teste; 0,60 m é recusado.

Dilatação das fronteiras agora usa a região envolvente de cada componente, e reaproveita o cálculo da orientação de chegada. No mesmo mapa registrado, o seletor caiu de 2002,6 ms (uma amostra anterior) para 627–693 ms em três novas amostras, mantendo a mesma meta. É melhora do seletor, não aceleração global da aplicação.

O resultado Nav2 agora preserva error_code e error_msg, incluindo-os no evento de falha. O teste integrado de parada espera o novo movimento começar, em vez de usar um atraso fixo e ler o resultado anterior.

## Estado do mapa e limitação encontrada

O RTAB-Map antigo abortava repetidamente com UNIQUE constraint failed: Word.id (245130). Não foi reparado nem apagado. Contêiner antigo preservado como nara_navigation_stack_archive_20261113; seus mapas continuam em nara-sim/evidence/maps. A sessão de demonstração está separada em nara-sim/evidence/demo-20261113/maps. Nav2 passou a alcançar metas nessa sessão. A origem do conflito no banco ainda precisa ser investigada.

Os scripts de inicialização agora reutilizam o diretório já montado no Nav2 e recusam uma configuração divergente. Isso evita misturar memória semântica de uma sessão com o SLAM de outra. Não é migração ou reparo do banco antigo.

## Desempenho e pendências

Duas câmeras MJPEG simultâneas, loopback, 12,2 s: frontal 10,35 fps (maior intervalo 332 ms), secundária 22,82 fps; gateway 93% de um núcleo; API de detecções mediana 2,27 ms. Não atingimos vídeo extremamente fluido nem demonstramos melhoria de 50 vezes.

Ainda pendentes: missão completa da terceira porta no Gazebo, exploração com cobertura total, rótulos confiáveis dos cômodos e YOLO generalista. Os batentes do museu usam OpenCV + RGB-D calibrado; YOLO11n fornece hipóteses de objetos e não foi treinado/validado para todas as portas reais. Apenas uma passagem foi registrada nesta sessão; não prometer pergunta entre duas portas quando só uma está observada.

## Roteiro curto para o professor

1. Mostrar as duas câmeras e o mapa originado dos sensores.
2. Abrir Assistente: “Quais sensores você tem?”; mostrar histórico e distinguir latência da conversa da execução.
3. Liberar controle; pedir deslocamento curto somente em espaço livre. Mostrar distância medida e “frear”.
4. Mostrar LangGraph e a execução das etapas.
5. Demonstrar Explorar com acompanhamento e botão Parar. Apresentar terceira porta e mapeamento completo como próximos ensaios, não como resultados concluídos.

## Evidências

Arquivos em nara-sim/evidence/demo-20261113: tests.log, build.log, live-demo.json, stop-live.json, browser-chat.json, browser-controls.json, corridor-intents.json, performance.json e selector-performance.json. live-demo.json preserva o primeiro teste de parada reprovado; stop-live.json contém a repetição correta. A falha original não foi apagada.

## ProjectZero

Job reutilizado: nara-responsive-autonomy-20261106. A etapa route_missions reteve 14 revisões de repositórios avaliados e 2 guias; o relatório declara zero revisões de utilidade aceitas e cobertura incompleta. Streaming falhou na validação de citação; semantic_exploration e efficient_dialogue falharam por uso de ferramenta fora do contrato. A pesquisa completa ainda não foi entregue.

Fontes efetivamente examinadas: Navigation2 bt_action_node.hpp (SHA 35d920348c447babf02889d82812993f3967298a, linhas 260–306: envio assíncrono e estado RUNNING), cabeçalho do executor LCAS topological_navigation (25b0e2304e6d70f1a5a690cb77fd76c2c47da8f2; leitura parcial, não prova de execução), trecho do CLAUDE.md de BehaviorTree.CPP (a9d6e5637f4a4fcd29fcd16b8db049de7c42006b; regras C++ não aplicadas ao Python). Nenhum desses repositórios foi instalado ou copiado. Bundle de orientação nara-navigation-20261113 purgado ao final.
