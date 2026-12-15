# Inspeção do batente selecionado — 14/11/2026

O pedido de travessia de um batente incerto solicitava `requested_door` sem ID. Isso enfileirava uma análise geral da cena e anunciava nova medição mesmo quando a fila recusava o evento. Repetir “a esquerda” podia produzir a mesma recusa sem investigar a região escolhida.

Agora o evento recebe o ID observado e congela o recorte no pacote RGB-D/TF da captura. A região é reprojetada com profundidade atual; alvo ausente, frame diferente, imagem vencida ou suportes não corroborados recusam o pedido. O processamento consulta uma vez o Antigravity sobre aquele recorte, com contexto da mesma imagem, e guarda a resposta junto ao keyframe. A descrição geral existente continua sendo produzida: não é ainda uma otimização para apenas uma chamada total.

O retorno imediato distingue pedido enfileirado de pedido recusado. Nenhuma classificação concede passagem, distância ao vidro ou aproximação ao puxador. As hipóteses de folha continuam dependendo da geometria; modelo dizendo “aberta” não cria portal.

## Resultado do teste visual real

Na imagem arquivada da porta esquerda, o modelo respondeu `open / glass_sliding` anteriormente. Após explicitar que transparência não significa abertura, uma nova consulta respondeu `open / hinged`, descrevendo uma folha projetada. O recorte mostra uma esquadria com elementos transparentes, mas a resposta não é confiável para determinar seu mecanismo ou liberação do vão. **A mudança de prompt não resolveu a classificação.** Não usá-la como prova de abertura.

Evidências: `nara-sim/evidence/selected-glass-inspection-20261114/`: contexto/recorte, resposta real e latência, testes e implantação. A análise usou o Antigravity instalado, sem comandos de robô; a sessão própria foi removida pela rotina de limpeza e a fila ficou com zero sessões próprias pendentes. Isso não afirma eliminação de retenção remota do provedor.

## Validação

622 testes passaram com dois avisos FastAPI. Casos novos cobrem seleção congelada apesar de mudança posterior da cena, alvo inexistente, outro frame, expiração, número limitado de perguntas focadas, correspondência do timestamp e mensagem verdadeira quando a fila recusa. O ensaio visual real continua classificado como **falha semântica**, não sucesso.

Pendências: aproximação perceptiva para observar o vidro/puxador de outro ângulo, evidência multivista suficiente e missão manual integral. As travessias frontal/lateral de portas abertas permanecem documentadas separadamente em [travessia observada](travessia-observada-e-precisao-temporaria.md).
