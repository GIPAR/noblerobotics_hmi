"""Freeze selected interaction evidence without overwriting earlier experiments.

No actuator calls, credential files, environment dump or detector weights are copied.
The snapshot describes the dirty working tree; HEAD alone is not its source version.
"""
import argparse
import hashlib
import json
import shutil
import subprocess
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def command(*args):
    return subprocess.check_output(args, cwd=ROOT, text=True, timeout=20).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    paths = set()
    for pattern in (
        'backend/agent/*.py', 'core/safety_bridge.py',
        'nara-sim/src/smartwheelchair/scripts/*.py', 'nara-sim/tests/test_*.py',
        'frontend/src/App.tsx', 'frontend/src/Components/Chat.tsx',
        'frontend/src/Components/LangGraphView.*', 'frontend/src/Components/Research.tsx',
        'frontend/src/Components/Teleop.css', 'frontend/src/services/TeleopService.tsx',
        'frontend/src/services/useRobotControl.ts',
        'frontend/src/Components/Dashboard/DetectionCamera.tsx',
        'frontend/src/Components/Dashboard/SwitchCode.tsx',
        'frontend/package.json', 'frontend/package-lock.json',
        'tools/check_natural_intents.py', 'tools/test_intent_parser.py',
        'tools/check_hmi_controls.cjs', 'tools/verify_cognitive_tests.sh',
        'tools/archive_interaction_evidence.py',
        'docs/research/*.json', 'docs/research/*.md', 'docs/cognitive-demo-2026-11.md',
        'run_cognitive_demo.sh', 'run_unified.sh', 'nara-sim/docker/Dockerfile.vision',
        'nara-sim/src/smartwheelchair/launch/research_navigation.launch.py',
        'nara-sim/models/*.json', 'nara-sim/evidence/natural-intents*.json',
        'nara-sim/evidence/hmi-controls.json', 'nara-sim/evidence/detections-live.*',
        'nara-sim/evidence/door-user-failure.*', 'nara-sim/evidence/langgraph-*.png',
        'nara-sim/evidence/projectzero/**/*.json',
        'nara-sim/evidence/projectzero/supplement/*',
        'nara-sim/evidence/interaction-validation/*',
    ):
        paths.update(p for p in ROOT.glob(pattern) if p.is_file())
    records = []
    for source in sorted(paths):
        relative = source.relative_to(ROOT)
        target = out / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        records.append({'path': str(relative), 'bytes': target.stat().st_size,
                        'sha256': hashlib.sha256(target.read_bytes()).hexdigest()})
    models = json.load(urllib.request.urlopen('http://127.0.0.1:11434/api/tags', timeout=10))['models']
    metadata = {
        'captured_at_unix': time.time(), 'branch': command('git', 'branch', '--show-current'),
        'base_commit': command('git', 'rev-parse', 'HEAD'),
        'source_is_dirty': bool(command('git', 'status', '--porcelain')),
        'docker_image_ids': command('docker', 'image', 'inspect', 'nara-hmi:vision',
                                    'nara-sim:jazzy', '--format', '{{.Id}}').splitlines(),
        'models': [{k: m[k] for k in ('name', 'digest', 'size')} for m in models
                   if m['name'] in ('qwen2.5:3b', 'qwen3.5:2b')],
        'weight_hashes': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in (ROOT/'nara-sim/models').glob('*.pt')},
        'files': records,
        'limits': ['This archive contains no new physical reverse trial.',
                   'The live door image is a new corridor capture, not the original user pose.',
                   'The intent corpus was used during refinement; it is not a blind holdout.',
                   'ProjectZero research is partial; supplemental sources are separate.',
                   'Weights and the complete training dataset remain separate artifacts.'],
    }
    (out/'provenance.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps({'output': str(out), 'files': len(records), 'bytes': sum(r['bytes'] for r in records)}))


if __name__ == '__main__':
    main()
