# Inspeção de porta e registro visual+ICP — 14/11/2026

## Resultado

A falha da terceira meta foi reproduzida com telemetria no ensaio 31. Os comandos alcançavam o último publicador, a cadeira percorria e girava segundo os encoders, e a transformação entre mapa e odometria mudava consideravelmente sem a meta ser alcançada. Na rodada 32, configurando registro visual+ICP no RTAB-Map, **cinco metas de observação foram alcançadas**. A percepção ainda não reuniu três vistas consistentes; não houve aproximação final, pegada ou tração.

A opção nova permanece **configurável e experimental**, sem alterar o modo visual padrão nem reiniciar a sessão principal. Um ensaio favorável não comprova robustez geral ou identifica sozinho a causa de todas as falhas.

## Diagnóstico com sinais da cadeia real

O verificador `tools/verify_handle_navigation_gazebo.py` passou a registrar, a cada aproximadamente 0,2 s durante cada meta de inspeção:

- pose de odometria e pose usada pela memória no mapa;
- velocidades medidas pela odometria;
- comandos `raw`, `bounded`, `safe` e `final`;
- estado da ponte, feedback e rota do Nav2;
- transformação publicada como `map_to_odom`, cujo sentido no adaptador é **odom ← map**.

A observação não cria outro publicador de velocidade. A execução continua sendo uma Action do Nav2 sob a mesma segurança. O prazo existente de 30 s sem progresso não foi ampliado. Cada trace só é tratado como terminal após resultado/cancelamento; um timeout de observação não reinicia a missão.

| Sinal do terceiro trecho 31 | Valor observado | O que sustenta |
|---|---|---|
| Duração registrada |62,09 s | Inclui períodos com progresso antes da janela final sem melhora |
| Percurso integrado dos encoders |3,219m | Odometria reportou deslocamento; não é distância real validada externamente |
| Rotação acumulada dos encoders |10,683rad | Muitas manobras, não simples espera pelo VLM |
| Ponte pronta |285/308 amostras | Não houve bloqueio contínuo pela segurança |
| Movimento na saída final |91,9% das amostras com comando registrado | Houve comando; não prova que toda roda realizou a referência |
| Mudança da translação odom ← map |2,135m entre extremos do trecho | Localização/mapa mudaram durante o controle; não é uma medida independente do erro absoluto |

Os logs do RTAB-Map também registraram recusas de loop closure por inconsistência do grafo. A coexistência desses sinais aponta para interação de manobra e localização. Não se removeu o veto de segurança nem se atribuiu toda falha exclusivamente a uma única causa.

![Terceiro trecho 31: distância, comandos e correção de localização](../../nara-sim/evidence/inspection-navigation-20261114/inspecao-sem-progresso-31.png)

A figura também foi exportada em PDF. Não foram sobrepostas posições de frames diferentes como se fossem a mesma referência física.

## Configuração ensaiada

O launch aceita `rgbd_registration:=visual|visual_icp`. A opção padrão `visual` explicita `Reg/Strategy=0`. `visual_icp` usa `Reg/Strategy=2`, preserva imagens RGB-D, grafo e scan registrado, e mantém os limites do fornecedor. A escolha só é aplicada no backend RGB-D; o modo `lidar` existente não foi substituído.

Isso segue o significado dos parâmetros no [código primário do RTAB-Map](https://github.com/introlab/rtabmap/blob/master/corelib/include/rtabmap/core/Parameters.h). A instalação local foi conferida diretamente: pacote 0.23.7 e seu catálogo `--params`. Uma consulta ROS somente de leitura ao nó ativo 32 confirmou:

```json
{
  "Reg/Strategy": "2",
  "Reg/Force3DoF": "false",
  "Icp/MaxTranslation": "0.2",
  "Icp/MaxRotation": "0.78",
  "Icp/MaxCorrespondenceDistance": "0.1",
  "Vis/MinInliers": "20",
  "RGBD/OptimizeMaxError": "3.0",
  "subscribe_scan": true
}
```

Não se diminuiu o mínimo de inliers, não se desabilitou a rejeição de erro de otimização e não se forçou um mapa planar para aprovar o teste. A detecção semântica da porta continua baseada em imagem/profundidade; a opção acima diz respeito ao registro do SLAM, não a transformar um scan em classificação de porta.

O [código primário do RotationShim no Nav2 Jazzy](https://github.com/ros-navigation/navigation2/blob/jazzy/nav2_rotation_shim_controller/src/nav2_rotation_shim_controller.cpp) também foi consultado durante o diagnóstico. Não se alterou o controlador, sua política de replanejamento ou `rotate_to_heading_once` nesta rodada. A presença dessa opção no binário foi conferida; não é um experimento de eficácia dela.

## Comparação observada e pendências

| Rodada | Metas de observação | Terceiro trecho | Percepção final |
|---|---|---|---|
|31, visual |2 sucessos, terceiro cancelado |3,219m/10,683rad de encoders, mudança de translação 2,135 m | Missão não aprovada |
|32, visual+ICP |5 sucessos |13,90s,0,665m/2,668rad de encoders, mudança de translação 0,231 m | Não reuniu três vistas consistentes; sem chegada ao puxador |

Nas outras metas 32, a mudança de translação entre início e fim ficou entre 0,023 m e 0,168 m. Esses valores são variações do registro local observadas em uma rodada, não erro contra ground truth nem percentis de confiabilidade. As consultas ao modelo também não foram congeladas entre 31/32; não se afirma um experimento causal perfeitamente controlado.

Foi preservada uma segunda reprodução: numa vista 32 o consultor reconheceu o puxador, mas sua caixa não recebeu suporte métrico, e a reprojeção anterior também não foi sustentada. A hipótese não foi promovida só pelo texto positivo. O diagnóstico em `hint-probe.log` conserva essa recusa para continuar melhorando a localização do detalhe.

Uma tentativa de observar poses do simulador via `Pose_V→TFMessage` não recuperou nomes de entidades (`truth_samples=0`). Esse observador foi movido para evidência marcada como falha, fora das ferramentas operacionais. O dump posterior de poses não é sincronizado ao trace e não foi usado para aprovar precisão. Nenhuma pose do mundo entra na escolha de meta, percepção ou movimento.

## Validação e estado operacional

- **543 testes aprovados**, dois avisos conhecidos FastAPI. Nenhuma alegação de que a suíte aprova os resultados físicos incompletos.
- Fonte, manifesto/hash, traces, logs Nav2/RTAB-Map, parâmetros ativos e figura PNG/PDF em `nara-sim/evidence/inspection-navigation-20261114`.
- Bancadas 31/32 encerradas após resultado terminal. A principal manteve mapa, pose e parada; não teve Gazebo/Nav2/gateway/câmera/braço reiniciados por esse experimento. O novo modo do SLAM **não foi ativado na principal**.
- AULO-LLM, sem commit/push. ProjectZero suspenso; as referências consultadas foram primárias e a evidência aplicada foi conferida na instalação local.

Próximo trabalho: repetir a navegação sob variação de vistas e registrar reprojeção/limites de suporte do puxador; depois validar chegada e espaço dos dedos. Ainda faltam integração da inspeção automática na missão HMI, pegada, confirmação humana, autorização de tração separada, abertura, soltura/recolhimento, reobservação e travessia. Cobertura integral de objetos e revisitas continuam no objetivo original.
