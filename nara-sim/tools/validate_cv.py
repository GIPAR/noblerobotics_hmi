from pathlib import Path
import sys,time,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src/smartwheelchair/scripts'))
import numpy as np
from nara_door_vision import frame_proposals,detect_doors
for path in (Path(__file__).resolve().parents[1]/'evidence/cv-validation').glob('*.npz'):
 data=np.load(path);print(path.name,list(data.keys()))
 started=time.perf_counter();proposals=frame_proposals(data['rgb']);print('proposals',proposals,'ms',(time.perf_counter()-started)*1000)
