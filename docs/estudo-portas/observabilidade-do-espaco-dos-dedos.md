# Espaço observado para os dedos — estudo de 14/11/2026

`nara_gripper_clearance.py` consulta a profundidade registrada para amostras dos dedos do mecanismo de estudo. Usa geometria calibrada do URDF, limites das juntas e poses do punho; não desloca a pegada para aprovar uma trajetória. Os pontos são classificados como espaço observado livre, proximidade de superfície observada ou desconhecido. Pontos atrás do retorno, fora da imagem, sem retorno ou calibração rígida válida não são espaço livre.

O caminho é interpolado em passos limitados de junta e uma grade dos pads; o orçamento de 512 poses recusa excesso. O resultado vale apenas para volumes amostrados dos dedos. Não certifica colisão contínua, braço inteiro, biomecânica ou segurança clínica. O chamador ainda precisa garantir idade dos sensores/TF e todos os demais interlocks.

O verificador físico passa a exigir esse exame antes das referências de aproximação. Contadores distinguem aproximação, fechamento e manutenção da posição: a rotina de encerramento pode publicar uma referência de manutenção recente, portanto não se deve inferir “zero publicações” de uma tentativa recusada. A proteção de contato antecipado permanece independente.

## Evidência que aprovou e que falhou

- Sete testes do módulo: ausência de profundidade, oclusão, campo de visão, calibração inválida, geometria do URDF, transformação rígida e limite de orçamento, incluindo pose real do contato reprovado. Integrados à suíte final de 520 testes, sem nova atuação aprovada por essa soma.
- Ensaio isolado24: percepção real e Nav2, mas navegação terminou sem controle válido, erro106. Não iniciou aproximação do braço ou pegada. As chegadas21/23 anteriores não tornam a navegação robusta por si só.
- Após essa falha, `inspect_gripper_camera_gazebo.py` fez somente consulta aos sensores na bancada24: idade da profundidade0,122s, 71.539 amostras livres, 7.350 próximas de superfície, 11.991 desconhecidas; primeiro waypoint não livre7. Resultado `near_observed_surface`, sem publicador de atuador. O registro observado do puxador serviu como consulta geométrica, nunca prova de chegada aceita.
- Hipóteses offline de avanço0..8cm não produziram caminho integralmente livre. Nenhum offset foi adotado. Pacote sensor, respostas, scripts e falha preservados em `nara-sim/evidence/observed-grasp-20261114`.

A bancada24 foi parada após guardar a evidência. A sessão principal não recebeu braço, navegação de teste nem esse adaptador físico. A missão completa de aproximação, pegada, confirmação humana, tração autorizada separadamente, soltura/recolhimento, reobservação e travessia continua pendente.
