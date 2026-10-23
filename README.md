# NOBLENARA HMI — AULO-LLM

Interface GIPAR preservada, integrada a Gazebo Harmonic, ROS 2 Jazzy, Nav2, RTAB-Map RGB-D e seleção 3D de robôs por perfis persistentes. A atuação por IA está desativada nesta fase.

- [Seleção 3D, arquitetura atual e documentação do código](docs/interface/README.md)
- [Estado do projeto e direção da IC — 16/10/2026](docs/revisao-2026-10-16/RELATORIO.md)
- [Explicação detalhada do código e dos fluxos](docs/revisao-2026-10-16/CODIGO.md)
- [Pesquisa sobre VLMs, mapas semânticos e avaliação](docs/revisao-2026-10-16/PESQUISA-VLM.md)
- [Executar a aplicação unificada](docs/unified/RUN.md)
- [Arquitetura e responsabilidades](docs/unified/ARCHITECTURE.md)
- [Validação e limites](docs/unified/VALIDATION.md)
- [Tutorial da interface original](docs/unified/README-legacy.md)

O gateway FastAPI atende a NARA simulada local. Outros robôs podem usar perfis ROSBridge e web_video_server com tópicos configuráveis. A entrada é `backend/app.py`; `backend/main.py` permanece como importação de compatibilidade, não como servidor independente de reconhecimento.

```bash
npm ci --prefix frontend
npm run build --prefix frontend
# Com a imagem base nara-sim:jazzy disponível:
docker build -f nara-sim/docker/Dockerfile.unified -t nara-hmi:jazzy .
bash nara-sim/tools/start_research_stack.sh
```

HMI: http://localhost:8000

Os relatórios HTML/PDF e o índice de blocos são gerados localmente e ficam fora do Git.
O build gera `docs/interface/code-map.json`. Para gerar o PDF da interface e o
relatório completo da revisão, sem iniciar ROS ou Gazebo:

```bash
npm exec --prefix frontend -- playwright install chromium
node tools/render_interface_report.cjs
node tools/render_research_review.cjs
```

Saídas: `docs/interface/arquitetura-interface.pdf` e
`docs/revisao-2026-10-16/relatorio.pdf`. As fontes Markdown e os geradores são versionados.

O robô inicia com parada travada. NARA_AI_ENABLED=0 mantém a atuação LLM/VLM pausada; a segurança continua independente da interface. Leia o guia de execução para reutilizar os mapas existentes e configurar os modelos e perfis opcionais.

As instruções anteriores à unificação estão preservadas em [README histórico](docs/unified/README-legacy.md). Elas documentam outra arquitetura e não devem ser combinadas com a inicialização atual.
