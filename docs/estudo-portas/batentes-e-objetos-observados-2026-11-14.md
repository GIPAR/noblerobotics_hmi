# Batentes visíveis e inventário de objetos — 14/11/2026

## Problemas reproduzidos

A sessão do operador mostrava um batente, embora a câmera visse duas esquadrias; a caixa no corredor não aparecia. O replay de `view-21.npz`, com RGB, profundidade, intrínsecos e TF originais, encontrou dois batentes com profundidade, mas apenas um vão comprovadamente aberto. A API ocultava candidatos geométricos mesmo quando os dois batentes tinham suporte métrico. Isso afetava apresentação; não autoriza remover a verificação de passagem.

O YOLOX instalado usa 80 classes COCO e não tem classe de caixa de papelão. Nenhum novo peso foi treinado nesta rodada. A correção complementar usa o consultor visual instalado para a hipótese de classe e RGB-D para medir uma superfície, sem afirmar que o YOLO passou a reconhecer caixas.

## Correções

- Batentes com dois lados medidos podem aparecer como **abertura incerta**, em `door_candidates`. Nunca são promovidos ao vetor de passagens abertas, nem geram eventos de travessia. Pares sem suporte continuam ocultos. Reprojeção visual limitada a 1,5s conserva alinhamento durante pequenas mudanças de câmera.
- Consultor instalado recebe a imagem nativa de 640×480, limitada a 960px no maior lado. O VLM local conserva orçamento menor. Caixas normalizadas continuam usando a calibração original.
- Vocabulário de cômodos aberto e normalizado: categorias inéditas são aceitas sem falha no schema, síntese, salvamento ou reabertura. Nomes antigos mantêm compatibilidade. Uma categoria continua sendo uma hipótese revisável.
- Inventário limitado a 32 propostas por imagem; removidos os limites antigos de três/oito objetos e o corte silencioso em doze no mapa. Não há preferência por inventário do laboratório. Esse orçamento por captura não prova cobertura de todos os objetos do cômodo.
- Uma superfície localizada em uma vista pode aparecer com `?`. A visualização não aumenta a confiança semântica, não cria autorização de navegação e exige concordância com a profundidade atual. Rótulos conflitantes ficam de fora.
- Segmentação por cor pode escolher uma faixa do fundo atrás de um objeto pequeno. Uma componente conectada por profundidade, com suporte nos contornos, pode substituí-la quando tem maior cobertura da caixa e fica efetivamente à frente. Mantidos alcance de 8m para localizar objetos, mínimo de pixels, limites de extensão e rejeição de partes da própria cadeira. Retornos finitos do fundo além de 8m podem corroborar separação; não viram objetos mapeados. Ausência de retorno não conta como evidência positiva.

## Evidência e resultados

| Verificação | Resultado | Escopo |
|---|---|---|
| Suíte isolada | 495 aprovados; dois avisos FastAPI conhecidos | Unidade/integração dos contratos, geometria e segurança |
| Verificações finais de anotação/geometria | 26 aprovados | Após compactar rótulos de visualização |
| Build React | aprovado | Não prova implantação do backend |
| Consulta real ao Antigravity, sala com mesa | `sala_de_reunioes`, seis propostas, 7,309s | Categoria fora do antigo enum; uma vista, não verdade do cômodo |
| Consulta real `view-21` | caixa de papelão, 8,035s | Profundidade de objeto acima de 8m; permaneceu sem posição |
| Consulta real `view-24` | caixa marrom, 7,979s | Replay RGB-D localizou superfície e gerou uma marcação como hipótese |
| Segmentação, 100 sementes | todas com superfície sustentada; mediana 5,052ms, P95 6,467ms | Um recorte calibrado; não tempo real garantido nem generalização visual universal |

As consultas reais criaram sessões próprias e o ledger confirmou exclusão dessas sessões. Isso não representa garantia sobre retenção remota. Respostas, hashes das imagens, pacote de origem, recorte calibrado e fontes com hashes estão em `nara-sim/evidence/door-frame-and-box-20261114` e `open-world-vision-20261114`. `replay_box.py` reproduz a associação sem nós ROS ou atuadores. O recorte de teste é extraído de sensores, sem coordenadas de objetos do Gazebo.

![Contorno de um vão aberto e de um batente cuja abertura é incerta](../../nara-sim/evidence/door-frame-and-box-20261114/contours-final.jpg)

![Hipótese visual da caixa corroborada por superfície RGB-D](../../nara-sim/evidence/door-frame-and-box-20261114/view-24-depth-verified.jpg)

## Implantação e pendências

A tentativa de preparar a recarga parou na verificação inicial: o operador havia liberado o controle e movido a cadeira. Nenhum serviço foi parado e nenhuma parada/movimento foi enviado. O backend e o consultor principal ainda usam o código carregado antes desta rodada. O build está preparado; recarregar ambos requer uma janela com parada explícita e salvamento do mapa. Não reiniciar Gazebo/Nav2 nem repor a posição do operador.

A aproximação manual completa ainda não foi aprovada. Os ensaios MPPI19/20 não demonstraram ganho suficiente:19 terminou no prazo do teste;20 sem controle válido. O experimento foi arquivado e sua opção retirada do código operacional; o controlador padrão foi preservado. A inflação do costmap foi corrigida no fonte para ultrapassar o raio externo do footprint com margem. Detalhes em `handle-grip-navigation-20261114`.

A cobertura de todos os objetos, consistência de instâncias/revisitas e missão manual com pegada, consentimento, tração, soltura/recolhimento e travessia continuam pendentes. Não há alegação de funcionamento em todo ambiente nem de validação clínica.


## Atualização posterior da implantação

Gateway/consultor recarregados após parada explícita e backup confirmado, preservando Gazebo/Nav2/ponte, mapa e pose. Navegador real confirmou dois contornos e uma hipótese de caixa. Ver [validação posterior e orçamento renovável](percepcao-visual-e-orcamento-renovavel.md). A pendência de recarga descrita acima é o registro histórico da primeira tentativa.
