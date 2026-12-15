"""Check measured pilot artifacts; a completed experiment is not a quality claim."""
import hashlib,json
from pathlib import Path
root=Path(__file__).resolve().parents[1]
report=json.loads((root/'nara-sim/evidence/door-training/evaluation.json').read_text())
weights=root/'nara-sim/models/doors_nara.pt'
assert hashlib.sha256(weights.read_bytes()).hexdigest()==report['weights_sha256']
manifest=json.loads((root/'nara-sim/evidence/door-training/manifest.json').read_text())
assert len(manifest)==report['training_captures']
for item in manifest:
 assert hashlib.sha256((root/item['path']).read_bytes()).hexdigest()==item['sha256']
assert {x['split'] for x in manifest}=={'train','val'}
assert len(report['results'])==3
for row in report['results']:
 source=root/'nara-sim/evidence/cv-validation'/f"{row['name']}.npz"
 assert hashlib.sha256(source.read_bytes()).hexdigest()==row['source_sha256']
 assert row['latency_ms']>0
assert report['tp']>=1, 'Pilot must demonstrate at least one held-out detection'
assert report['tp']==sum(row['tp'] for row in report['results'])
assert report['fn']==sum(len(row['manual_boxes'])-row['tp'] for row in report['results'])
assert report['fp']==sum(len(row['predicted_boxes'])-row['tp'] for row in report['results'])
print(f"Pilot: precision={report['precision']}, recall={report['recall']}; limited data, not production qualification")
print('DOOR_EVIDENCE_OK')
