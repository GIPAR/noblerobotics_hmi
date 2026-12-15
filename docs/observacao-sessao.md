# Acompanhar uma tentativa de navegação

O coletor `tools/observe_navigation.py` acompanha uma sessão já iniciada. Ele
consulta apenas os endpoints locais GET `/api/state`, `/api/navigation` e
`/api/perception/detections`; não envia comandos ao robô nem inicia serviços.

Na raiz do repositório, com a HMI e o gateway em execução:

```bash
python3 tools/observe_navigation.py /tmp/nara-tentativa.jsonl --duration 120 --interval 0.5
```

Use um nome de arquivo diferente para cada tentativa: o coletor não sobrescreve
arquivos. `Ctrl+C` encerra a coleta antes do prazo, preservando as linhas já
gravadas. Para outra porta local, por exemplo, acrescente
`--url http://127.0.0.1:8001`; apenas HTTP loopback sem credenciais é aceito.
`--timeout` ajusta a espera por requisição, em segundos. As consultas são
sequenciais, portanto o intervalo real pode ser maior quando o serviço demora.

Para incluir identificadores e geometria dos portais, pose da visita e eventos
de transição de ambiente, acrescente `--mapping-interval 5`. Essa opção solicita
o snapshot do grafo por GET a cada cinco segundos (intervalo permitido: 1 a 60).
Ela é desativada por padrão. Apenas esses campos estruturados selecionados são
gravados; descrições, keyframes e pontos são descartados. O endpoint pode enviar
informações adicionais ao coletor em memória, mas elas não são gravadas. Cada
resposta é limitada a 1 MiB; um mapa maior será registrado como `invalid_response`.

Cada linha JSON traz horário UTC, tempo decorrido e resultado individual das
três consultas, incluindo falha de conexão ou HTTP sem copiar o texto do erro.
A seleção explícita registra pose, sinalização de parada e sensores, estado e
progresso da navegação, e as medidas/identificadores de batentes observados.
O evento `EVENT_DOOR_CLEARANCE_BLOCKED` vincula a etapa e a porta à versão da
grade avaliada. Na aproximação, os contadores indicam quantas poses ficaram
desconhecidas, ocupadas ou fora do mapa. No alinhamento e na travessia, indicam
quantas faixas falharam na ligação com a pose atual ou foram interrompidas antes
de a cadeira inteira poder sair. Cada faixa entra na contagem pelo seu primeiro
impedimento.
Não grava as imagens, a conversa, pessoas, credenciais, histórico completo,
respostas brutas ou cabeçalhos. O arquivo contém coordenadas e deve ser tratado
como informação de localização; é criado com permissão `0600`. O coletor não
envia autenticação. Se o gateway exigir autenticação, será registrado o código
HTTP `401` ou `403`, sem credenciais nem detalhes da resposta.

O registro é uma amostragem, não um vídeo nem uma gravação completa do ROS:
eventos entre amostras podem não aparecer, e a existência de uma medição não
significa que o vão esteja livre. Para correlacionar com o relato, anote fora do
arquivo a hora e o que você pediu, evitando dados pessoais. Se a HMI não estiver
ativa, o arquivo registra `unavailable` para as consultas afetadas.
