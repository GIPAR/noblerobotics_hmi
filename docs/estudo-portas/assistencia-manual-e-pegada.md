# Assistência à porta manual: diálogo, geometria e contato

Atualização posterior: [supervisor de pegada e identidade do mundo carregado](supervisor-de-pegada-e-mundo-carregado.md). Abaixo fica o registro da primeira integração; os resultados posteriores e correções de ensaio estão na atualização.

Estado em 13/11/2026. AULO-LLM, sem commit/push. Complementa [o cenário ativo](acesso-por-senha-e-cenario-ativo.md). Ensaios de bancada não equivalem ao aceite da missão completa da cadeira.

## Diálogo implementado

Uma porta aparentemente fechada oferece auxílio ou aproximação ao puxador. A escolha seguinte fica por conversa, vinculada à porta, pose, mapa, geração e época de movimento. Mudança de contexto ou validade de 120 segundos expirada exige nova referência. Não usa coordenadas do cenário.

`backend/agent/manual_door.py` executa a escolha no novo nó `assist_door`. Pedido de auxílio informa que não há canal externo configurado: nenhuma mensagem é enviada a outra pessoa. Aproximação exige puxador medido em três vistas independentes, perfil explícito de alcance, localização, footprint em espaço conhecido livre, consulta `ComputePathToPose` e revisão da cena antes de `NavigateToPose`. A resposta informa despacho, sem inventar chegada. Não abre a folha nem autoriza avançar segurando a porta.

A primeira implementação falhou em cinco dos oito casos: o classificador binário encaminhou pedidos de auxílio à conversa, e houve texto afirmando atuação inexistente. Relatório inicial preservado. A escolha agora usa **uma chamada Qwen local com schema restrito `AssistanceTurn`**, apenas enum, sem prosa/coordenadas/velocidades. O código mantém o ID observado. Confirmação genérica a uma pergunta com duas alternativas exige esclarecimento, independentemente do modelo. É veto de consentimento, não catálogo de comandos. Parada continua independente da inferência.

Qwen2.5:3b: **8/8** expectativas de assistência e **13/13** comandos contextuais anteriores. Amostra com modelo carregado: aproximadamente **135–173 ms** nas escolhas; início a frio separado no JSON. Casos incluem auxílio, puxador, desistência, negação, sensores e “sim”. Corpus usado para refinamento, não teste cego nem garantia universal. Nenhum caso envia movimento.

## Puxador e posição de aproximação

`nara_closed_doors.handle_support` exige profundidade compacta dentro da proposta visual e retornos mais distantes numa faixa externa. Um plano uniforme visto através do vidro não vira puxador. Só poses independentes contam; pontos e poses acompanham âncora SLAM. Restart exige reobservação. É filtro conservador: pode rejeitar puxadores reais, sobretudo próximos da folha, e não resolve todos os materiais transparentes/reflexivos.

`nara_handle_approach.candidates` usa ponto medido e alcance configurado. Rejeita altura incompatível, espaço desconhecido e colisão do footprint. Cena girada/transladada produz propostas equivalentes, sem preferência pelos eixos do laboratório. Não certifica ergonomia ou estabilidade postural.

JSON de alcance via `NARA_HANDLE_REACH_PROFILE`: `lateral_m`, `forward_m`, `height_min_m`, `height_max_m`. **Não há alcance humano padrão no runtime.** Precisa de calibração explícita para estudo/ocupante. O inicializador encaminha a variável sem inventar valores.

## Física e prova isolada

Gerador corrigido: portas manuais passivas, com colisões, limites, atrito, amortecimento e feedback. Só a automática mantém motor. Um servo mantendo zero impediria a abertura pela mão.

`tools/verify_manual_grip_gazebo.py` usa a folha gerada e uma bancada com suporte móvel, extensão, dois dedos em contato/fricção e sensor no punho. Contêiner sem rede, ROS_DOMAIN_ID=216 e GZ_PARTITION próprio. Não contém a cadeira do operador nem publica alvo de abertura na folha.

| Condição | Abertura |
|---|---:|
| Inicial | 0 m |
| Após posicionar os dedos, sem pegada | 0 m |
| Após deslocar suporte com dedos abertos | 0 m |
| Após pegada e deslocamento ao longo do trilho | 0,3006 m |

Suporte percorreu 0,3406 m; pico no punho **0,785 N**, tração ~6,92 s. Demonstra acoplamento por contato à folha passiva. **Não é limite seguro humano:** bancada sem gravidade, dedos rígidos, sem tecidos/distribuição de pressão. Ainda não cobre supervisão contínua de força nem consentimento durante uma missão da cadeira.

Falhas preservadas: logger do Gazebo incompatível com raiz somente leitura; nome do plugin corrigido para biblioteca instalada; primeira aproximação dos dedos colidiu antes da pegada. A trajetória final de bancada evita essa colisão inicial.

Reprodução a partir da raiz do projeto:

```bash
docker run --rm --network none --tmpfs /tmp \
  -e ROS_LOG_DIR=/tmp/roslogs -e ROS_DOMAIN_ID=216 \
  -e GZ_PARTITION=nara_manual_grip_validation \
  -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=/workspace \
  -v "$PWD:/workspace" nara-hmi:vision \
  python3 /workspace/tools/verify_manual_grip_gazebo.py \
  /workspace/nara-sim/evidence/door-access-20261113/manual-grip-bench.json
```

## Braço da ocupante e limites atuais

`occupant_arm.xacro`, optativo com `assistance_arm:=true`, acrescenta ombro yaw/pitch, cotovelo, colisões, inércias, controles e sensor ForceTorque no punho. Versão estática continua padrão. Teste verifica Xacro, sensor preservado no SDF e cinemática exportada: mão em repouso `[0,15; -0,195; 0,73]` m; estendida à direita `[-0,12; -0,725; 0,99]` m, frame base.

Cinemática não prova atuação física. Mão esférica do avatar ainda não reproduz os dedos da bancada. Faltam integração da pegada, supervisor de força, confirmação de mão firme, autorização de deslocamento e envelope do braço estendido. Controle desse braço não foi habilitado na sessão principal.

## Estado verificado e pendências

- **326 testes**, build e `HMI_COGNITIVE_OK` aprovados. Dois avisos de depreciação FastAPI já existentes; aviso do chunk Three.js.
- Gateway reiniciado após backup SLAM e parada confirmados. Mapa `f1e6ab9508bf49289e17ca2cbfbe20e5`, localizado, origem, sem missão ativa.
- Fluxo conversacional está no gateway. Ensaio completo HMI diante de observação verdadeira de porta fechada segue pendente.
- **Gazebo principal ainda executa os modelos anteriores à remoção dos motores manuais e ao braço optativo.** Nova física verificada na bancada; recarregar a simulação exige preservar o estado. Arquivos gerados não substituem entidades já executando.
- Pendentes do objetivo: puxador/abertura com ocupante e consentimento; chegada real à mesa; cobertura/oclusão de objetos; cômodos e revisitas em ambientes variados.

Evidências em `nara-sim/evidence/door-access-20261113`: corpora inicial/final, `contextual-after-manual.json`, `manual-grip-bench.json`, logs das falhas e snapshots do gateway. Código no worktree sem commit.

## Fontes primárias

- [Gazebo Harmonic — Detachable Joints](https://gazebosim.org/api/sim/8/detachablejoints.html): restrições de topologia/contato. Não usado para simular pegada por ligação remota neste ensaio.
- [Gazebo Harmonic — ForceTorque](https://gazebosim.org/api/sim/8/classgz_1_1sim_1_1systems_1_1ForceTorque.html): trocar frame não muda o ponto de aplicação da força.
- [DetachableJoint oficial](https://github.com/gazebosim/gz-sim/blob/gz-sim8/src/systems/detachable_joint/DetachableJoint.hh): estado inicial solicita ligação; cuidado necessário para não representar consentimento antes da escolha humana.
