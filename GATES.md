# Gates: demonstração cognitiva NARA

OWNS: backend/**, core/**, nara-sim/**, frontend/src/**, tools/**, docs/**, run_unified.sh, run_cognitive_demo.sh, README.md, .gitignore, GATES.md

Scope: Comandos locais tipados, portas por YOLO/RGB-D, VLM por eventos, HMI e demonstração mensurada no Gazebo; drone fica como próxima plataforma, sem protocolo informado.

- [x] G1: Regressão e eventos comprovam parada independente, deduplicação, falhas e resultados tipados.
  CHECK: bash tools/verify_cognitive_tests.sh
  EXPECT: COGNITIVE_TESTS_OK
  EVIDENCE: automatic-evidence=v1; definition-sha256=6dd2312e5137a85e32fe2342b90cafd1ffb1cc6ed7177210b46547caef11b823; exit=0; EXPECT=matched; output-sha256=944e8aff0a388b2980fc8baa8e503aebb5ecad6ac911e6ae3014e1f1165c5f23; output-bytes=24430; shell=/bin/sh; cwd=/home/aulo/Projetos/noblerobotics_hmi; path=269691e848d9/22 entries

- [x] G2: Detector YOLO treinado executa em capturas reservadas e publica métricas reproduzíveis.
  CHECK: python3 tools/verify_door_evidence.py
  EXPECT: DOOR_EVIDENCE_OK
  EVIDENCE: automatic-evidence=v1; definition-sha256=cd422a82c45706e13eb1ee70add1858c420d65485802b0beb10d5930cb710f7c; exit=0; EXPECT=matched; output-sha256=36227e560059cd026e57236519514c94271ab0baa5892216838a0b6c7e19b95b; output-bytes=95; shell=/bin/sh; cwd=/home/aulo/Projetos/noblerobotics_hmi; path=269691e848d9/22 entries

- [x] G3: Build da HMI e demonstração real verificam texto, deslocamento, parada e VLM no Gazebo.
  CHECK: python3 tools/verify_demo_evidence.py
  EXPECT: DEMO_EVIDENCE_OK
  EVIDENCE: verified=2026-12-04; exit=0; EXPECT=matched; output-sha256=8a4359288bfcfd0a331c565826fc3c2e00f84542187a5acb0d0b294eef19d2ff; output-bytes=574; shell=/bin/sh; cwd=/home/aulo/Projetos/noblerobotics_hmi; criteria=8/8; demo-sha256=bcc7e317efc1bd5abb5251e64230a96845bbdb7b657f778a83ad898843d0b10f; ui-sha256=68f60cf29d1c0d6a9508f573455be3b4fedb6f77650fbd23d0726e3f5600010c; skew-h=0.0

- [x] G4: Relatório distingue resultados medidos, limitações e apresentação ao professor; notas do Obsidian conectadas.
  CHECK: python3 tools/verify_g4_closure.py
  EXPECT: G4_CLOSURE_OK
  EVIDENCE: verified=2026-12-04; exit=0; EXPECT=matched; output-sha256=37634c6cbd8910ab8b26aa896dcb9aa7620aa45a8e0e31f0b4810bbb58640bb9; output-bytes=967; shell=/bin/sh; cwd=/home/aulo/Projetos/noblerobotics_hmi; criteria=8/8; repo-report-sha256=3bd824509b1273e8c00763fe490f48bb5a7991cc31a87f7aa50c96eaa1dace9c; artigo-sha256=5348372036129ee2723098de3d66c4af78954b957c74d9d3bdb68ff6c6ac3977; apresentacao-sha256=6c3187b7c70907ae346017d365c28feecb62dd2a077e3e721f139a0c13abeb5a; dificuldades-sha256=f0c32dcbe447899dde8ebc9a20016b2ca9ee1d43212c15ca724bea84d9d8621; obsidian-notes=142; wikilinks=1615; broken=0; orphans=0
