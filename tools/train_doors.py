"""Local pilot: weak aperture labels on archived ZED frames, separate manual audit.

This is scenario-specific training, not evidence of generalization to real doors.
Run inside nara-hmi:vision. Existing RGB-D audit captures never enter training.
"""
import argparse, hashlib, json, random, shutil, sys, time
from pathlib import Path
import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'nara-sim/src/smartwheelchair/scripts'))
from nara_door_vision import frame_proposals


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--epochs',type=int,default=100)
    args=parser.parse_args();torch.set_num_threads(4)
    out=ROOT/'nara-sim/evidence/door-training';out.mkdir(parents=True,exist_ok=True)
    for split in ('train','val'):
        for kind in ('images','labels'):(out/kind/split).mkdir(parents=True,exist_ok=True)
    seen=set();records=[]
    for path in sorted((ROOT/'nara-sim/evidence/maps/sessions').glob('*/*.jpg')):
        rgb=cv2.cvtColor(cv2.imread(str(path)),cv2.COLOR_BGR2RGB)
        digest=hashlib.sha256(path.read_bytes()).hexdigest()
        if digest in seen:continue
        seen.add(digest);boxes=frame_proposals(rgb)
        if not boxes:continue
        # Multiple morphology scales can propose the same aperture. Duplicate
        # targets teach contradictory assignments; retain one box per opening.
        unique=[]
        for box in boxes:
            l,t,r,b=box['bbox']
            candidate=[l*640,t*480,r*640,b*480]
            if not any(iou(candidate,[v*scale for v,scale in zip(other['bbox'],[640,480,640,480])])>.3 for other in unique):
                unique.append(box)
        boxes=unique
        records.append((path,boxes,digest))
    random.Random(42).shuffle(records)
    manifest=[]
    # Split by capture, never by augmented copy. Validation below is weak-label
    # agreement only. The manual held-out audit is reported separately.
    for i,(path,boxes,digest) in enumerate(records):
        split='val' if i%5==0 else 'train';stem=f'frame-{i:04d}'
        shutil.copyfile(path,out/'images'/split/(stem+'.jpg'))
        lines=[]
        for box in boxes:
            l,t,r,b=box['bbox'];lines.append(f'0 {(l+r)/2} {(t+b)/2} {r-l} {b-t}')
        (out/'labels'/split/(stem+'.txt')).write_text('\n'.join(lines))
        manifest.append({'path':str(path.relative_to(ROOT)),'sha256':digest,'split':split,'source':'opencv_weak_label','boxes':boxes})
    if len(records)<10:raise RuntimeError('Insufficient captured positive examples')
    (out/'data.yaml').write_text(f'path: {out}\ntrain: images/train\nval: images/val\nnames:\n  0: door\n')
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    from ultralytics import YOLO
    model=YOLO('yolo11n.pt')  # Official pretrained backbone; download by Ultralytics.
    model.train(data=str(out/'data.yaml'),epochs=args.epochs,imgsz=512,batch=8,
                device='cpu',workers=0,project=str(out),name='pilot',exist_ok=True,
                seed=42,deterministic=True,plots=False,cache=False,amp=False,
                degrees=5,translate=.15,scale=.4,perspective=.0002,patience=35,freeze=10,optimizer="AdamW",lr0=.001)
    weights=out/'pilot/weights/best.pt'
    target=ROOT/'nara-sim/models/doors_nara.pt';target.parent.mkdir(exist_ok=True)
    shutil.copyfile(weights,target)
    audit(YOLO(str(target)),manifest,target,out)


def iou(a,b):
    l,t=max(a[0],b[0]),max(a[1],b[1]);r,d=min(a[2],b[2]),min(a[3],b[3])
    intersection=max(0,r-l)*max(0,d-t)
    return intersection/max(1,(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-intersection)


def audit(model,manifest,weights,out):
    # Manually inspected aperture boxes (640x480), including tiny distant doors.
    annotations={'door-real':[[394,96,523,420]],'classroom':[[0,0,384,479]],
                 'corridor-textured':[[278,196,285,241],[352,193,362,242]]}
    results=[];tp=fp=fn=0
    for name,truth in annotations.items():
        source=ROOT/'nara-sim/evidence/cv-validation'/f'{name}.npz'
        rgb=np.load(source)['rgb'];bgr=cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)
        started=time.monotonic();prediction=model.predict(bgr,conf=.4,imgsz=416,verbose=False)[0]
        boxes=prediction.boxes.xyxy.tolist();scores=prediction.boxes.conf.tolist();unmatched=list(truth);hits=0
        for box in boxes:
            if unmatched:
                best=max(unmatched,key=lambda other:iou(box,other))
                if iou(box,best)>=.5:unmatched.remove(best);hits+=1
        tp+=hits;fp+=len(boxes)-hits;fn+=len(truth)-hits
        cv2.imwrite(str(out/f'audit-{name}.jpg'),prediction.plot())
        results.append({'name':name,'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
                        'manual_boxes':truth,'predicted_boxes':boxes,'scores':scores,
                        'latency_ms':round((time.monotonic()-started)*1000,2),'tp':hits})
    report={'model':'YOLO11n','weights_sha256':hashlib.sha256(weights.read_bytes()).hexdigest(),
            'training_captures':len(manifest),'label_source':'OpenCV weak labels, not human ground truth',
            'audit':'3 separately captured manual audit images; same simulated world, not real-world evaluation',
            'iou_threshold':.5,'confidence_threshold':.4,'tp':tp,'fp':fp,'fn':fn,
            'precision':tp/max(1,tp+fp),'recall':tp/max(1,tp+fn),'results':results}
    (out/'evaluation.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))

if __name__=='__main__':main()
