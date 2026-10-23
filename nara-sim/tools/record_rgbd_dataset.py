#!/usr/bin/env python3
"""Coleta keyframes medidos para comparar mapeamento offline; não movimenta a NARA."""
import argparse
import io
import json
import time
from pathlib import Path
import numpy as np
import requests

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output',type=Path,required=True)
parser.add_argument('--frames',type=int,default=30)
args=parser.parse_args()
if not 1<=args.frames<=300:parser.error('--frames deve estar entre 1 e 300')
args.output.mkdir(parents=True,exist_ok=True)
index=[];last_stamp=None
for _ in range(args.frames):
    response=requests.get('http://localhost:8000/api/mapping/keyframe.npz',timeout=5)
    response.raise_for_status()
    with np.load(io.BytesIO(response.content),allow_pickle=False) as packet:
        stamp=float(packet['stamp_s'])
        if stamp!=last_stamp:
            name=f'{len(index):06d}.npz'
            if (args.output/name).exists():raise SystemExit('Escolha uma pasta nova para preservar o dataset existente.')
            (args.output/name).write_bytes(response.content)
            index.append({'file':name,'stamp_s':stamp,'frame_id':str(packet['frame_id'])})
            last_stamp=stamp
    time.sleep(1)
(args.output/'index.json').write_text(json.dumps({'source':'measured_rgbd_with_odom_tf','pose_graph_optimized':False,'frames':index},indent=2))
print(f'{len(index)} keyframes em {args.output}')
