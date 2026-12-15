# Soltura e recolhimento supervisionados na bancada NARA

Registro de 14/11/2026, `AULO-LLM`, sem commit/push. Complementa [a tração com rodas e ocupante](ocupante-pegada-e-rodas.md). O ensaio usa a NARA exportada do Xacro, rodas, gravidade, avatar articulado, sensores de contato e punho, com folha passiva. Não movimenta a sessão principal da HMI.

## Diagnóstico reproduzido

A reprodução inicial falhou antes da soltura: dedos na posição neutra engancharam no topo do puxador durante a descida. O alvo do punho não foi alcançado, com contato registrado no puxador e força elevada. Abrir os dedos antes da aproximação, usando o curso assimétrico já calibrado desta bancada, permitiu completar a pegada e a abertura. Esse curso não é uma folga inferida para portas desconhecidas.

Na rodada seguinte, o recolhimento parou em **9,361 N**, acima do limite de **8 N**. O registro de todas as amostras mostrou que não havia contato recente naquele instante. O alvo do ombro mudou **+0,01376 rad** em uma fronteira de trecho que deveria limitar os passos a **0,002 rad**.

A rotina gerava cada rampa a partir da posição medida. Como a chegada de cada trecho aceitava um erro de acompanhamento, a posição medida ainda diferia do último alvo enviado. Começar o próximo trecho por essa posição fazia o controlador receber um salto e, nesse caso, uma inversão de referência. Diminuir o tamanho dos passos dentro de cada trecho não eliminava a descontinuidade entre eles.

## Correção

`nara_arm_geometry.joint_reference_ramp` usa o último alvo enviado como início da próxima rampa. A posição medida é usada apenas quando ainda não existe referência para a articulação. O retorno medido continua decidindo chegada, e os vetos de força, torque, validade do sensor e posição da cadeira permanecem ativos.

A regressão com os valores capturados falhou antes da correção: o primeiro passo foi +0,014 rad. Depois, todos os passos ficaram no sentido solicitado e dentro de 0,002 rad. Também foram verificados inicialização sem alvo anterior, não alteração dos dicionários de entrada e rejeição de valores não finitos/passo inválido.

A primeira rodada física com referência contínua permaneceu abaixo de 8 N, mas foi **reprovada por retorno do punho desatualizado**: houve uma lacuna registrada de aproximadamente 170 ms, acima dos 150 ms exigidos. O limite de validade não foi aumentado. O registro detalhado de juntas/contatos foi limitado a 20 Hz e o executor explicitamente limitado a duas threads, reduzindo a carga de instrumentação. A verificação de violação e a retenção do pico continuam em **todos os callbacks do punho**, inclusive entre registros detalhados. Isso não demonstra que a instrumentação foi a única causa da lacuna de comunicação.

## Primeira sequência completa aceita

| Medida | Resultado |
| --- | --- |
| Abertura ao terminar a tração | 1,5924 m |
| Abertura após soltar e recolher | 1,6580 m |
| Deslocamento da cadeira na tração | 1,6012 m |
| Trechos autorizados pelo operador de teste | 7 |
| Maior força no punho durante a tração | 3,0005 N |
| Maior força no punho durante a soltura/recolhimento | 7,5951 N |
| Deslocamento durante o recolhimento | 0,00008 m |
| Tempo de tração | 43,20 s |
| Tempo da tração até o final do recolhimento | 179,99 s |

Os dois pads tocavam o puxador na conclusão da tração. A separação foi medida antes do recolhimento, a cadeira permaneceu parada, não houve violação retida e `ArmEnvelopeInterlock` confirmou a pose recolhida. Uma revisão independente conferiu o resultado e todas as amostras detalhadas, incluindo a regra de registrar toda violação mesmo fora do intervalo de 20 Hz.

A folha não tem motor; o aumento da abertura depois da tração foi medido, não uma correção imposta ao modelo. Os números não comprovam que a folha fica imobilizada após a soltura. A verificação considera a posição final medida; uma missão completa ainda deve reobservar a abertura antes de atravessar.

## Escopo e limites

Este resultado é **mecânica isolada**, com montagem inicial de bancada. As coordenadas do puxador são configuração explícita desse teste. Não contém aproximação a partir da câmera, Nav2, consentimento real na HMI nem o último publicador da aplicação. Os sete consentimentos são eventos do operador de teste; não devem ser apresentados como diálogo humano executado.

Os limites 8 N / 2 Nm / 150 ms são critérios desta bancada, não limites clínicos ou biomecânicos. O avatar e os dedos são proxies rígidos. Os ganhos e colisões foram preservados nesta correção; não se removeu o vidro, aumentou o limite de força nem introduziu liberação genérica de segurança.

O recolhimento é lento e usa a trajetória de estudo. Ainda não é planejamento de colisões do braço para qualquer ambiente. Uma execução aprovada não demonstra confiabilidade geral. Falhas anteriores por força e comunicação permanecem arquivadas.

## Evidência reproduzível

`nara-sim/evidence/manual-release-20261114` contém:

- `baseline.log`: enrosco na aproximação;
- `preopen.log`, `.release-trace.json` e `preopen-failure-review.json`: abertura inicial corrigida, mas pico de força reprovado;
- `reference-red.log` / `reference-green.log`: regressão de continuidade de alvos;
- `reference.log`, `.release-trace.json`, `reference-review.json`: referência contínua, reprovada por sensor desatualizado;
- `trace-budget.json`, `.log`, `.world`, `.release-trace.json` e `accepted-first-review.json`: primeira sequência completa aceita;
- `forca-recolhimento.png` / `.pdf`: figura dos registros. A curva final é amostrada a 20 Hz; o máximo indicado vem de todos os callbacks;
- `source-provenance.json` e diretórios de fontes por variante: hashes, imagem Docker e fonte testado.

## Repetição e verificação final

A repetição com os mesmos bytes do mundo também terminou com saída 0, abertura completa, separação e braço recolhido. Medidas: 1,5923 m ao concluir a tração, 1,6575 m após recolher, pico de 2,9979 N na tração e **7,8458 N** no recolhimento, deslocamento de 0,00016 m durante o recolhimento. Foram sete trechos autorizados no teste e 179,83 s da tração ao fim do recolhimento. Nenhuma violação foi retida.

`final-review.json` confere as duas saídas de contêiner, os dois resultados, os registros detalhados, os hashes dos mundos idênticos e os limites preservados. Duas execuções conhecidas não estabelecem confiabilidade para outras disposições, forças ou mecanismos.

Suíte final: **391 testes aprovados**, dois avisos FastAPI conhecidos. A sessão principal foi consultada sem comandos de movimento: mesma identidade de mapa, origem, parada ativa e exploração inativa. Nenhum restart principal foi necessário. O braço permanece desativado na HMI. A integração completa à HMI, a travessia após nova medição da abertura e a validação em outras geometrias continuam pendentes.
