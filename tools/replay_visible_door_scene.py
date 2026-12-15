"""Read-only RGB-D replay of the actual camera; no ROS or action client."""
import json
import sys
import time
from collections import deque
from pathlib import Path
from types import SimpleNamespace
import threading
import cv2
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'nara-sim/src/smartwheelchair/scripts'))
from nara_door_vision import DoorVisionDetector
from nara_detection_preview import annotate,bind_door_ids,door_camera_view
from nara_visit_memory import VisitMemory

cv2.setNumThreads(1)
root=Path(sys.argv[1]);saved=np.load(root/'current-camera.npz')
rgb=saved['rgb'];depth=saved['depth_m'];k=saved['intrinsics'];transform=saved['optical_to_fixed']
detector=DoorVisionDetector()
started=time.monotonic();doors=detector.detect(rgb,depth,k,transform);ms=1000*(time.monotonic()-started)
candidates=detector.visual_candidates
frame_id=str(saved['frame_id'].item());stamp=float(saved['stamp_s'])
# Capture poses are only metadata here; all detection uses the calibrated image.
capture={'x':float(transform[0,3]),'y':float(transform[1,3]),'yaw':float(np.arctan2(transform[1,0],transform[0,0])),
         'frame_id':frame_id,'stamp_s':stamp}
memory=VisitMemory()
memory.register_doors(doors,capture,'recorded-1')
bind_door_ids(doors,candidates,[],memory.portals,frame_id)
frame={'received_at':0.,'capture_pose':[capture['x'],capture['y'],capture['yaw']],
       'doors':doors,'door_candidates':candidates,'stamp_s':stamp}
mapping=SimpleNamespace(memory=memory,lock=threading.RLock(),detection_preview=frame,detection_frames=deque([frame]))
rows=[]
for elapsed in (.1,.7,1.4,1.7,2.2,2.9,3.5,4.1):
    mapping.packet=(rgb,depth,k,transform,stamp,elapsed-.05)
    view=door_camera_view(mapping,elapsed)
    rows.append({'elapsed_s':elapsed,'doors':len(view['doors']),'candidates':len(view['door_candidates'])})
    if elapsed==2.2:
        jpeg=annotate(rgb,view['doors'],[],stamp,view['door_candidates'])
        (root/'reprojected-contours-2s.jpg').write_bytes(jpeg)
occluded=depth.copy();occluded[np.isfinite(occluded)]=.4
mapping.packet=(rgb,occluded,k,transform,stamp,2.15)
occluded_view=door_camera_view(mapping,2.2)
result={'profile':detector.profile,'detector_ms':round(ms,2),'detected_doors':len(doors),'detected_candidates':len(candidates),
        'registered_portals':len(memory.portals),'timeline':rows,
        'occluded_count':len(occluded_view['doors'])+len(occluded_view['door_candidates']),
        'scope':'Recorded calibrated real simulation camera; detector miss and occlusion simulated in replay. Not a live traversal.'}
(root/'contour-replay.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
assert rows[4]['doors']+rows[4]['candidates']==len(doors)+len(candidates)
assert result['occluded_count']==0
assert rows[-1]['doors']+rows[-1]['candidates']==0
