# Continuidade de visita após reinício

Registro de 14/11/2026, `AULO-LLM`, sem commit/push. Complementa [objetos e mesa memorizada](identidade-objetos-e-mesa-memorizada.md).

## Falha reproduzida

Na retomada do ensaio RGB-D, `VisitMemory` criou `region-2` sem atravessar porta: havia uma posição salva, mas nenhuma foto a menos de 0,80 m da posição atual. O fallback criava outra região. O relógio lógico também somava o último timestamp inteiro a cada reinício, mesmo sem reiniciar o simulador.

Duas regressões falharam antes da correção: retomada na última posição longe de fotos criava outro cômodo; retomada sem associação espacial única também criava outro. Não se usou inventário do Gazebo para corrigir identidade.

## Comportamento atual

- Antes de usar TF para retomar uma visita salva, `MappingService` exige localização SLAM validada. Uma TF disponível sozinha não confirma a continuidade do mapa.
- Se a posição localizada estiver a menos de 0,35 m da última posição salva, conserva a última visita, mesmo com orientação diferente e sem foto próxima.
- Caso contrário, usa a região de capturas salvas próximas somente se houver uma única região candidata no mesmo frame. Fotos dos dois lados de uma porta constituem ambiguidade.
- Sem correspondência única, informa `resume_pending=true` / `awaiting_unique_place_match` e aguarda evidência. Não cria outra sala e não associa novas capturas à visita arbitrariamente.
- Um evento interno `localization_resume` registra a evidência da retomada; ele não é `EVENT_ROOM_TRANSITION` nem dispara nova entrada em sala.
- O relógio do simulador é preservado quando já está adiante. Quando retrocede, aplica apenas a diferença necessária para continuar a linha temporal. A última pose salva permanece no arquivo durante uma espera ambígua.

Não se fundem ou apagam automaticamente regiões históricas criadas pelo bug. A retomada em outra posição ainda exige evidência localizada; este procedimento não prova relocalização universal nem identifica cômodos apenas por proximidade.

## Verificação

- 40 testes direcionados de visita/porta/gate passaram, incluindo retorno por porta, captura atrasada, falta de localização, relógio reiniciado, ambiguidade dos dois lados e três reinícios sucessivos.
- Memória real congelada do ensaio anterior foi carregada/persistida três vezes na última pose observada: manteve `region-2` e duas regiões históricas, sem criar uma terceira, sem publicar transição e sem inflar timestamps. Isso preserva o histórico anterior, não repara seu erro original.
- Suíte completa: **389 testes aprovados**, dois avisos FastAPI conhecidos.
- Após parada e backup, somente gateway e ponte foram recarregados. Gazebo/Nav2 principais permaneceram ativos. Mapa `3b11cc8de1704aa686acf4bfc4c621e3`, uma região antes/depois, `region-1` preservada, `resume_pending=false`, localização `slam_session_continued`, cadeira na origem com parada ativa.
- A checagem inicial do trabalho anterior esperava exclusivamente `slam_session_continued`, mas recebeu `slam_match_observed`. Esse estado também confirma localização. O relatório agora distingue a condição aceita pelo SLAM da verificação demasiado restrita.

Artefatos: `nara-sim/evidence/visit-resume-20261114/{red.log,green.log,tests.log,before.json,backup.json,after.json,real-memory/result.json}`. Nenhum movimento principal ou modificação das branches de referência.

## Pendências do objetivo

Duplicatas/fragmentos de objetos ainda aparecem em vistas laterais; o replay completo não equivale a mapeamento de todos os móveis. Classificação e revisita de cômodos por portas precisam de ensaio integrado. A abertura manual ainda não tem soltura/recolhimento aceitos sob o limite de força; o braço principal permanece desativado.
