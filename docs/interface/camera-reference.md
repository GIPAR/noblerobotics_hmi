# Montagem das câmeras: referência original

Consulta somente por `git show`, em 07/10/2026, no repositório protegido
`/home/aulo/Projetos/noblenara`, `origin/development` commit
`924fc5f166918d0a89cd6fa48887f9d86dc6c598`. Nenhum arquivo ou branch dessa
referência foi alterado.

Arquivo de referência: `nara-sim/src/smartwheelchair/urdf/narawheelchair.gazebo`.

| Montagem | Referência original | Cópia HMI antes | Cópia HMI corrigida |
|---|---|---|---|
| ZED `camera_joint` XYZ (m) | -0.41, 0, 1.34 | 0.80, 0, 1.34 | -0.41, 0, 1.34 |
| ZED RPY (rad) | 3.14, 3.14, 3.14 | 0, 0.12, 0 | 3.14, 3.14, 3.14 |
| Usuário `camera_user_joint` XYZ (m) | 0.25, 0.2847, 1.065 | Igual | Igual |
| Usuário RPY (rad) | 3.14, 2.94, 0.4 | Igual | Igual |

A ZED traseira olha para frente e pode incluir a estrutura da cadeira no campo
visual; a montagem deslocada para a frente removia essa estrutura da imagem.
A câmera de usuário está direcionada para o assento. Isso descreve a simulação,
não confirma o dispositivo físico como sendo uma câmera do tablet.

O frame óptico corrigido para RGB-D/REP-103 foi mantido. A montagem mudou somente
na cópia HMI da AULO-LLM. O mundo foi recarregado para aplicar a montagem; o mapa
anterior e os bancos RTAB-Map foram copiados para `nara-sim/evidence/maps/backups/`
antes do reinício. Nenhuma missão de movimento foi usada na verificação.

Frames ROS recebidos após o reinício: ZED `/noblenara/alfa/camera_link/image`,
640×480, frame `noblenara/alfa/camera_optical_link`; usuário
`/noblenara/alfa/camera_user`, 800×800. Evidências em
`.impeccable/review/camera-reference.json` e `camera-*-original-mount.png`.
