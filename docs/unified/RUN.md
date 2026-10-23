# Executar

Na branch `AULO-LLM` de `noblerobotics_hmi`:

```bash
npm install --prefix frontend
npm run build --prefix frontend
docker build -f nara-sim/docker/Dockerfile -t nara-sim:jazzy .
docker build -f nara-sim/docker/Dockerfile.unified -t nara-hmi:jazzy .
bash nara-sim/tools/start_research_stack.sh
```

Para reutilizar os mapas anteriores, defina `NARA_MAPS_HOST=/home/aulo/Projetos/noblenara/nara-sim/evidence/maps` antes do último comando. Essa pasta contém dados experimentais; não é uma dependência de código. Sem essa variável, a pasta de dados é criada dentro deste repositório.

Com Gazebo e Nav2 já rodando, `bash run_unified.sh` substitui apenas gateway e segurança. O antigo `nara_agent_app` é parado antes de criar o novo escritor final. A HMI de produção fica em `http://localhost:8000`, o grafo em `/langgraph`. Desenvolvimento: `npm run dev --prefix frontend`, com proxy HTTP/WebSocket no Vite para a mesma API.

Login local preservado da HMI: `gipar` ou `user`, senha de desenvolvimento existente `usergipar`; para outro ambiente, configure `NARA_HMI_PASSWORD`. O sistema ainda é uma aplicação de pesquisa local: esse login de interface não constitui controle de acesso completo aos endpoints ROS. Não exponha essa configuração como serviço público.

Reconhecimento opcional: `MONGO_URI_LOCAL` ou `MONGODB_URI`, banco `reconhecimento_db`, coleção `vetores_faciais`, campos `username`/`name`/`nome`, `vetores` (histogramas LBP de 256 posições), `preferences`. Ausência do banco não bloqueia navegação. Perfis são candidatos com rejeição por distância e ambiguidade; três observações concordantes permitem contextualizar o diálogo. Nenhuma identidade é inventada quando não há perfil. O classificador não concede privilégio de administrador.

## Estado inicial
A aplicação reinicia com parada travada. Liberar controle é explícito e depende dos sensores e do processo de segurança. Explorar abre uma nova missão; Parar invalida comandos antigos. Resetar no corredor arquiva a sessão e cria outra, preservando os arquivos anteriores. Abrir o mapa ou a página LangGraph não deve iniciar navegação.

## Verificação
```bash
docker run --rm -v "$PWD:/workspace" -e PYTHONPATH=/workspace nara-hmi:jazzy bash -c 'python3 -m unittest discover -s /workspace/nara-sim/tests -v'
```

Os testes geométricos usam fixtures e os de sincronização usam estados controlados. Eles não demonstram exploração completa de todos os cômodos. A avaliação experimental deve incluir portas em diferentes ângulos, oclusões, iluminação, retorno por outro acesso, perda de localização, atraso de inferência e parada durante uma missão.

O relatório técnico está em [NARA-Arquitetura-Unificada.pdf](NARA-Arquitetura-Unificada.pdf); os resultados detalhados e limitações estão em [VALIDATION.md](VALIDATION.md). Para gerar novamente o PDF após editar `REPORT.html`:

```bash
node nara-sim/tools/render_unified_report.cjs
```
