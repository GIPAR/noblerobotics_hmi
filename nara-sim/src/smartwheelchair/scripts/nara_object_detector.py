"""Replaceable object detector; RGB images in, normalized proposals out.

YOLOX-s COCO weights from OpenCV Zoo. Inference stays in the perception
worker; detections are hypotheses and never authorize robot motion.
"""
from pathlib import Path
from typing import Protocol
import os
import time
import cv2
import numpy as np

COCO = ('person bicycle car motorcycle airplane bus train truck boat traffic_light fire_hydrant '
        'stop_sign parking_meter bench bird cat dog horse sheep cow elephant bear zebra giraffe '
        'backpack umbrella handbag tie suitcase frisbee skis snowboard sports_ball kite baseball_bat '
        'baseball_glove skateboard surfboard tennis_racket bottle wine_glass cup fork knife spoon bowl '
        'banana apple sandwich orange broccoli carrot hot_dog pizza donut cake chair couch potted_plant '
        'bed dining_table toilet tv laptop mouse remote keyboard cell_phone microwave oven toaster sink '
        'refrigerator book clock vase scissors teddy_bear hair_drier toothbrush').split()
PORTUGUESE = {'person':'pessoa','chair':'cadeira','bench':'banco','dining_table':'mesa','tv':'monitor',
              'laptop':'computador','couch':'sofá','potted_plant':'planta','sink':'pia','bottle':'garrafa',
              'book':'livro','keyboard':'teclado','refrigerator':'geladeira'}


class ObjectDetector(Protocol):
    status: dict
    def detect(self, rgb: np.ndarray) -> list[dict]: ...


class YoloXDetector:
    def __init__(self, path=None, threshold=.65):
        self.path=Path(path or os.getenv('NARA_DETECTOR_MODEL',str(Path(__file__).resolve().parents[3]/'models/yolox_s.onnx')))
        self.threshold=threshold;self.net=None
        self.status={'backend':'opencv_dnn_yolox','model':self.path.name,'state':'waiting','classes':len(COCO)}
        grids=[];strides=[]
        for stride in (8,16,32):
            y,x=np.mgrid[:640//stride,:640//stride]
            grids.append(np.stack((x,y),axis=-1).reshape(-1,2))
            strides.append(np.full((x.size,1),stride))
        self.grid=np.concatenate(grids);self.strides=np.concatenate(strides)

    def detect(self,rgb):
        started=time.monotonic()
        try:
            if self.net is None:
                if not self.path.is_file():raise FileNotFoundError(f'Pesos ausentes: {self.path.name}')
                self.net=cv2.dnn.readNetFromONNX(str(self.path))
                self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
                self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
            h,w=rgb.shape[:2];scale=min(640/w,640/h)
            # OpenCV Zoo YOLOX expects RGB 0..255, top-left padding value 114.
            padded=np.full((640,640,3),114,dtype=np.float32)
            resized=cv2.resize(rgb,(int(w*scale),int(h*scale)))
            padded[:resized.shape[0],:resized.shape[1]]=resized
            self.net.setInput(padded.transpose(2,0,1)[None])
            proposals=self.decode(self.net.forward(),w,h,scale)
            self.status.update(state='ready',detections=len(proposals),latency_ms=round((time.monotonic()-started)*1000,1),error=None)
            return proposals
        except Exception as exc:
            self.status.update(state='unavailable',error=f'{type(exc).__name__}: {str(exc)[:160]}')
            return []

    def decode(self,output,width,height,scale):
        detections=np.asarray(output)[0].copy()
        if detections.shape!=(len(self.grid),85):raise ValueError('Saída incompatível com YOLOX COCO')
        detections[:,:2]=(detections[:,:2]+self.grid)*self.strides
        detections[:,2:4]=np.exp(np.clip(detections[:,2:4],-20,20))*self.strides
        score=detections[:,4,None]*detections[:,5:];classes=score.argmax(axis=1);scores=score.max(axis=1)
        boxes=detections[:,:4];boxes[:,:2]-=boxes[:,2:4]/2
        result=[]
        for kind in np.unique(classes[scores>=self.threshold]):
            indices=np.flatnonzero((classes==kind)&(scores>=self.threshold)&np.isfinite(boxes).all(axis=1))
            keep=cv2.dnn.NMSBoxes(boxes[indices].tolist(),scores[indices].tolist(),self.threshold,.45)
            for index in np.asarray(keep).reshape(-1):
                i=indices[index];x,y,w,h=boxes[i]/scale
                bbox=[float(np.clip(x/width,0,1)),float(np.clip(y/height,0,1)),
                      float(np.clip((x+w)/width,0,1)),float(np.clip((y+h)/height,0,1))]
                if bbox[0]>=bbox[2] or bbox[1]>=bbox[3]:continue
                label=COCO[int(kind)]
                result.append({'label':PORTUGUESE.get(label,label.replace('_',' ')), 'class_name':label,
                               'bbox':bbox,'score':round(float(scores[i]),4),'source':'detector','detector_model':'yolox_s_coco'})
        return sorted(result,key=lambda p:p['score'],reverse=True)[:12]
