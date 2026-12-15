"""Replay stored measured patches in their final SLAM frame, no actuators.

This is association-only evidence. Historical depth pixels were not archived;
it cannot rerun segmentation or establish ground-truth object counts.
"""
import copy,hashlib,json,sys
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'nara-sim/src/smartwheelchair/scripts'))
from nara_mapping import RGBDMap
from nara_object_grounding import rebased_instance,category_key
from nara_object_surfaces import table_points


def run(source,output):
    source=Path(source);data=json.loads(source.read_text());output=Path(output);output.mkdir(parents=True,exist_ok=True)
    poses={int(k):v for k,v in data['slam_continuity']['poses'].items()}
    records=[]
    for obj in data['objects']:
        for field in ('instance_evidence','table_surface_evidence'):
            for patch in obj.get(field,[]):
                current=rebased_instance(patch,poses) if field=='instance_evidence' else {
                    **patch,'points':table_points({'table_surface_evidence':[patch]},poses)}
                records.append((patch['stamp_s'],obj['id'],obj['label'],field,current))
    mapping=RGBDMap();assignments=[]
    for stamp,old_id,label,field,patch in sorted(records,key=lambda r:(r[0],int(r[1].split('-')[-1]))):
        position=np.median(patch['points'],axis=0)
        surface=patch if field=='table_surface_evidence' else None
        instance=patch if field=='instance_evidence' else None
        target=mapping.find_correspondence(label,position,surface=surface,instance=instance)
        if target is None:
            target={'id':f'track-{len(mapping.objects)+1}','label':label,'label_aliases':[],
                'x':float(position[0]),'y':float(position[1]),'z':float(position[2])}
            mapping.objects.append(target)
        target['label_aliases']=list(dict.fromkeys(target['label_aliases']+[label]))
        target['label_conflict']=len({category_key(v) for v in target['label_aliases']})>1
        target.setdefault(field,[]).append(copy.deepcopy(patch))
        assignments.append({'stamp_s':stamp,'historical_id':old_id,'label':label,'track_id':target['id']})
    report={'scope':__doc__,'source':str(source),'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
        'historical_tracks':len(data['objects']),'reassociated_tracks':len(mapping.objects),
        'objects':mapping.objects,'assignments':assignments}
    (output/'association.json').write_text(json.dumps(report,indent=2,ensure_ascii=False))
    print(json.dumps({k:report[k] for k in ('historical_tracks','reassociated_tracks')},ensure_ascii=False))
    print([(o['id'],o['label_aliases'],o['label_conflict']) for o in mapping.objects])


if __name__=='__main__':run(sys.argv[1],sys.argv[2])
