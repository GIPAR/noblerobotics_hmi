# Tração assistida pelo publicador de segurança

Registro de 14/11/2026, `AULO-LLM`, sem commit/push. Continuação do [consentimento separado](consentimento-separado-e-cena-gazebo.md). O comportamento está implementado e verificado no ensaio isolado; não foi ativado na sessão principal da HMI.

## Problema e implementação

A tração da bancada anterior publicava diretamente no controlador das rodas. Já a ponte principal vetava toda condução com braço estendido. Era necessário colocar o supervisor de pegada na mesma cadeia do último publicador, sem transformar “liberar controle” em uma liberação do braço.

`AssistedTraction` recebe a sessão de consentimento e uma leitura local, atômica e não bloqueante dos sensores. Valida a atualidade da amostra e a época de controle; usa `ManualPullSession.tick()` para solicitar somente avanço linear limitado. Não executa inferência, navegação, planejamento do braço ou publicação nos motores. O leitor não pode fazer RPC nem esperar por tópicos dentro do callback de segurança.

`SafetyNavigationBridge` aceita esse adaptador somente por construção explícita, sem tópico de bypass nem opção de desbloqueio pelo modelo. Quando existe uma assistência, a sessão reserva o movimento até a soltura medida, inclusive depois de interrupção ou conclusão. Comandos normais de teleoperação/Nav2 são descartados; depois da soltura é necessário um comando novo.

Durante a tração, o último publicador continua exigindo:

- liberação de controle válida, heartbeat recente e ausência de parada de emergência;
- scanners **frontal e traseiro** recentes e trajeto livre pelo mesmo filtro de colisão da condução normal;
- retorno recente das articulações do braço;
- pegada e força atuais, deslocamento e abertura medidos e direção consistente;
- autorização separada vinculada à operação, mapa, cena e revisão.

A exceção estrita é permitir braço **medido como estendido** durante essa operação limitada. Retorno antigo do braço continua vetado. Nenhum comando de rotação ou velocidade normal é reaproveitado. Um veto do último publicador interrompe a assistência e consome a autorização; recuperar sensores ou heartbeat não a reinicia.

Na inicialização normal, sem esse adaptador, a ponte conserva a condução anterior. Não há configuração implícita de alcance, força humana ou consentimento.

## Teste que reproduziu a ausência da ligação

Dezoito testes iniciais exercitaram o supervisor real e `SafetyNavigationBridge.tick()` e falharam antes da ligação (`final-writer-red.log`). Depois passaram. A suíte foi ampliada para cobrir parada imediata, comandos enfileirados, fim/liberação, perda e retorno de pegada, força, idade de sensores, mapa/frame/geração, navegação, épocas, leitura ausente/futura e falha do leitor. Esses testes usam mensagens/sensores de fixture; não são ensaios físicos dessas falhas.

Suíte completa final: **445 testes aprovados**, dois avisos FastAPI conhecidos (`tests-writer-limits.log`).

## Ensaio real no Gazebo isolado

`tools/verify_occupant_grip_gazebo.py --wheeled --consent-dialogue --final-writer` restaura os dois scanners GPU LiDAR originais da NARA exportada e a calibração de seus frames. A física mantém rodas, avatar articulado, dedos de contato, sensor do punho, gravidade e folha passiva. O teste verifica que há apenas um publicador ROS de `/cmd_vel`: a ponte de segurança. Sua função antiga de condução direta não publica nesse modo.

O primeiro ensaio interrompeu antes da tração: a sessão começou antes de a ponte reconhecer a nova época de liberação. Os turnos seguintes já enxergavam a operação interrompida. O protocolo da bancada foi corrigido para **esperar a confirmação da liberação antes de iniciar** a sessão; não se removeu o veto da ponte. A falha está preservada em `physical-writer.log`.

A segunda rodada terminou com saída 0:

| Medida | Resultado |
| --- | --- |
| Deslocamento da cadeira | 0,25160 m |
| Abertura ao concluir a tração | 0,24761 m |
| Abertura depois de recolher | 0,31061 m |
| Pico no punho durante a tração | 2,93929 N |
| Pico durante soltura/recolhimento | 7,84849 N |
| Deslocamento durante recolhimento | inferior a 0,000001 m |

Houve duas confirmações distintas roteirizadas, interpretadas pelo Qwen local em 269 e 253 ms. As solicitações antes das confirmações eram zero. Foram observadas somente velocidades lineares entre 0 e 0,04 m/s, sem rotação. Separação e braço recolhido foram verificados por contato/articulações, sem violação de força retida. A revisão dos artefatos está em `final-writer-review.json`, junto dos resultados, registros de comandos, amostras de força, mundo e fontes arquivadas.

## Limites e próximo passo

Este é um ensaio de mecanismo com **configuração inicial explícita de bancada**, não aproximação localizada pela câmera ou missão completa da HMI. O leitor usa os encoders da folha do simulador para medir abertura; o adaptador para uma porta sem encoder ainda deve usar geometria observada, sem posição interna do mundo. As falas são do operador de teste roteirizado, não de uma pessoa pela interface. Os limites 8 N / 2 Nm não têm validação biomecânica ou clínica. Um ensaio aprovado não demonstra confiabilidade geral.

O próximo passo é ligar a aproximação ao puxador observado, a pegada e o diálogo ao adaptador de sensores/atuadores da HMI, reobservar a abertura após soltar e só então pedir a travessia. A inicialização deve aguardar a mesma confirmação de controle validada aqui. A sessão principal não foi reiniciada nem movimentada; braço continua desativado nela. Todos os objetos/cômodos ainda não foram mapeados; cobertura, associação de instâncias, revisitas e variações de portas continuam no objetivo integral.
