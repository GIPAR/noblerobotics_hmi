"""Generate file blocks from sources; imports and protocol contracts stay distinct."""
import ast
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'docs/interface'
EXTENSIONS = {'.py', '.ts', '.tsx', '.css', '.cjs', '.mjs', '.sh', '.yaml', '.yml', '.xacro', '.gazebo', '.html', '.js'}
ROOTS = ['frontend/src', 'frontend/public/assets/selection', 'backend', 'core', 'nara-sim/src/smartwheelchair/scripts',
         'nara-sim/src/smartwheelchair/launch', 'nara-sim/src/smartwheelchair/config',
         'nara-sim/src/smartwheelchair/urdf', 'tools']
PURPOSES = {
    'App.tsx': 'Sessão, seleção e navegação entre as telas.',
    'Intro.tsx': 'Login original e animação de entrada.',
    'RobotSelection.tsx': 'Ponte de sessão/API para o HTML original de seleção.',
    'prototype.js': 'Cena e carrossel copiados do HTML aprovado pelo usuário.',
    'integration.js': 'Cadastro de robô, importação e mensagens para React.',
    'build_selection_revision.py': 'Revisão por conteúdo do iframe e dos arquivos da seleção antes do build.',
    'selectionRevision.ts': 'Revisão gerada para invalidar o cache da cena de seleção.',
    'verify_selection_visual.cjs': 'Verificação do JPEG original e do reflexo com a NARA cadastrada na GPU local.',
    'verify_selection_keyboard.cjs': 'Teclado sem clique prévio, formulário e retorno entre seleção, aba e operação.',
    'index.html': 'Página de seleção original com o fundo do laboratório.',
    'RobotModel.tsx': 'Carregamento CAD/GLB/STL/OBJ e carrossel Three.js.',
    'RobotRegistry.ts': 'API de cadastro, upload e descoberta de tópicos.',
    'ROS2Service.ts': 'Transporte ROSBridge ou gateway do robô selecionado.',
    'Store.ts': 'Sessão visual, perfil e tópicos selecionados.',
    'Map.tsx': 'Mapa observado e conversão de clique em destino métrico.',
    'TeleopService.tsx': 'Joystick, WASD e parada por perda de foco.',
    'Dashboard.tsx': 'Câmera principal, câmera secundária e mapa lateral.',
    'ArchitecturePage.tsx': 'Linha do tempo e blocos do código real.',
    'robots.py': 'Cadastro persistente, modelos e câmeras por tópico ROS.',
    'auth.py': 'Sessão assinada e autorização de administrador.',
    'people.py': 'Autenticação e encerramento da sessão.',
    'app.py': 'Entrada do gateway integrado ao executor ROS.',
    'nara_web_server.py': 'HTTP, WebSocket, mapa e comandos do gateway.',
    'nara_agent_node.py': 'Adaptador ROS e execução determinística local.',
    'safety_bridge.py': 'Veto por sensores e autorização de movimento.',
}


def layer(path):
    if path.startswith('frontend/'): return 'Interface'
    if path.startswith('backend/'): return 'Backend'
    if path.startswith('core/'): return 'Controle e segurança'
    if '/scripts/' in path: return 'Adaptador ROS'
    if path.startswith('nara-sim/'): return 'Configuração ROS / Gazebo'
    return 'Ferramentas'


def build():
    paths = sorted({p for directory in ROOTS for p in (ROOT / directory).rglob('*')
                    if p.is_file() and p.suffix in EXTENSIONS and '__pycache__' not in p.parts and 'vendor' not in p.parts}
                   | {ROOT / 'run_unified.sh'})
    nodes, edges = [], []
    ids = {str(p.relative_to(ROOT)) for p in paths}
    for p in paths:
        source = p.read_text(errors='replace')
        key = str(p.relative_to(ROOT))
        symbols, dependencies = [], []
        if p.suffix == '.py':
            try:
                tree = ast.parse(source)
                symbols = [n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
                for n in ast.walk(tree):
                    if isinstance(n, ast.Import): dependencies.extend(a.name for a in n.names)
                    elif isinstance(n, ast.ImportFrom):
                        base = n.module or ''
                        if n.level:
                            folder = p.parent
                            for _ in range(n.level - 1): folder = folder.parent
                            base = '.'.join(folder.relative_to(ROOT).parts) + ('.' + base if base else '')
                        dependencies.extend([base] + [base + '.' + a.name for a in n.names])
            except SyntaxError: pass
            for module in dependencies:
                candidates = [module.replace('.', '/') + '.py', module.replace('.', '/') + '/__init__.py']
                candidates += ['nara-sim/src/smartwheelchair/scripts/' + module + '.py']
                for target in candidates:
                    if target in ids and target != key: edges.append({'source': key, 'target': target, 'kind': 'import'})
        elif p.suffix in {'.ts', '.tsx', '.css'}:
            symbols = re.findall(r'export\s+(?:async\s+)?(?:function|class|const|type|interface)\s+(\w+)', source)
            for module in re.findall(r'(?:from\s*|import\s*)[\'"]([^\'"]+)[\'"]', source):
                if not module.startswith('.'): continue
                candidate = (p.parent / module).resolve()
                for variant in [candidate] + [Path(str(candidate) + e) for e in ['.ts', '.tsx', '.css', '/index.ts']]:
                    target = str(variant.relative_to(ROOT))
                    if target in ids: edges.append({'source': key, 'target': target, 'kind': 'import'}); break
        future = any(t in key for t in ['backend/agent/', 'Research.', 'SceneView.', 'LLMService.', '/Chat.'])
        nodes.append({'id': key, 'name': p.name, 'layer': layer(key), 'lines': len(source.splitlines()),
                      'purpose': PURPOSES.get(p.name, ('Estilos de '+p.stem+'.') if p.suffix=='.css' else ('Configuração de '+p.stem+'.') if p.suffix in {'.yaml','.yml','.xacro','.gazebo', '.html', '.js'} else (source.splitlines()[0][:120] if source else 'Arquivo de apoio.')),
                      'symbols': symbols, 'status': 'IA preservada / fase futura' if future else 'Referência preservada; fora da HMI atual' if p.name in {'RobotModel.tsx','ArchitecturePage.tsx','ArchitecturePage.css'} else 'Código do repositório'})
    for source, target, label in [
        ('frontend/src/Components/RobotSelection.tsx', 'frontend/public/assets/selection/index.html', 'iframe · página aprovada'),
        ('frontend/public/assets/selection/index.html', 'frontend/public/assets/selection/prototype.js', 'script · cena original'),
        ('frontend/public/assets/selection/index.html', 'frontend/public/assets/selection/integration.js', 'script · integração'),
        ('frontend/public/assets/selection/integration.js', 'frontend/src/Components/RobotSelection.tsx', 'postMessage · origem/janela/canal verificados'),
        ('frontend/src/services/RobotRegistry.ts', 'backend/robots.py', 'HTTP · cadastro/modelos/tópicos'),
        ('frontend/src/App.tsx', 'backend/people.py', 'HTTP · sessão/login/logout'),
        ('frontend/src/services/ROS2Service.ts', 'nara-sim/src/smartwheelchair/scripts/nara_web_server.py', 'HTTP/WS · gateway'),
        ('backend/robots.py', 'nara-sim/src/smartwheelchair/scripts/nara_agent_node.py', 'ROS · imagem e grafo de tópicos'),
    ]:
        if source in ids and target in ids: edges.append({'source': source, 'target': target, 'kind': 'contract', 'label': label})
    edges = list({(e['source'], e['target'], e['kind']): e for e in edges}.values())
    data = {'version': 1, 'nodes': nodes, 'edges': edges,
            'limits': 'Importações extraídas do código; contratos HTTP/ROS declarados. Não é rastreamento de execução nem prova de que cada módulo está ativo.'}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / 'code-map.json').write_text(json.dumps(data, ensure_ascii=False, indent=2))
    print(f'Mapa gerado: {len(nodes)} arquivos e {len(edges)} conexões.')


if __name__ == '__main__': build()
