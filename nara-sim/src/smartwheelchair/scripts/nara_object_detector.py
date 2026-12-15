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
PORTUGUESE = {
    'person': 'pessoa', 'bicycle': 'bicicleta', 'car': 'carro', 'motorcycle': 'moto',
    'airplane': 'avião', 'bus': 'ônibus', 'train': 'trem', 'truck': 'caminhão',
    'boat': 'barco', 'traffic_light': 'semáforo', 'fire_hydrant': 'hidrante',
    'stop_sign': 'placa de pare', 'parking_meter': 'parquímetro', 'bench': 'banco',
    'bird': 'pássaro', 'cat': 'gato', 'dog': 'cachorro', 'horse': 'cavalo',
    'sheep': 'ovelha', 'cow': 'vaca', 'elephant': 'elefante', 'bear': 'urso',
    'zebra': 'zebra', 'giraffe': 'girafa', 'backpack': 'mochila', 'umbrella': 'guarda-chuva',
    'handbag': 'bolsa', 'tie': 'gravata', 'suitcase': 'mala', 'frisbee': 'frisbee',
    'skis': 'esquis', 'snowboard': 'snowboard', 'sports_ball': 'bola', 'kite': 'pipa',
    'baseball_bat': 'taco de beisebol', 'baseball_glove': 'luva de beisebol',
    'skateboard': 'skate', 'surfboard': 'prancha', 'tennis_racket': 'raquete',
    'bottle': 'garrafa', 'wine_glass': 'taça', 'cup': 'xícara', 'fork': 'garfo',
    'knife': 'faca', 'spoon': 'colher', 'bowl': 'tigela', 'banana': 'banana',
    'apple': 'maçã', 'sandwich': 'sanduíche', 'orange': 'laranja', 'broccoli': 'brócolis',
    'carrot': 'cenoura', 'hot_dog': 'cachorro-quente', 'pizza': 'pizza', 'donut': 'rosquinha',
    'cake': 'bolo', 'chair': 'cadeira', 'couch': 'sofá', 'potted_plant': 'planta',
    'bed': 'cama', 'dining_table': 'mesa', 'toilet': 'vaso sanitário', 'tv': 'monitor',
    'laptop': 'computador', 'mouse': 'mouse', 'remote': 'controle remoto',
    'keyboard': 'teclado', 'cell_phone': 'celular', 'microwave': 'micro-ondas',
    'oven': 'forno', 'toaster': 'torradeira', 'sink': 'pia', 'refrigerator': 'geladeira',
    'book': 'livro', 'clock': 'relógio', 'vase': 'vaso', 'scissors': 'tesoura',
    'teddy_bear': 'ursinho', 'hair_drier': 'secador', 'toothbrush': 'escova de dentes',
}

# Impossible outdoor/street/wildlife COCO classes that produce indoor false
# positives (e.g., handrails boxed as 'airplane'/'avião', wall keypads/signs
# boxed as 'traffic_light'/'semáforo') and must never enter indoor assistive
# preview, persistent 3D object maps, or semantic room voting.
OUTDOOR_EXCLUDED_COCO_CLASSES = frozenset({
    'airplane', 'traffic_light', 'fire_hydrant', 'parking_meter',
    'boat', 'train', 'bus', 'truck', 'car', 'motorcycle',
    'surfboard', 'skis', 'snowboard', 'kite',
    'giraffe', 'elephant', 'zebra', 'bear', 'horse', 'cow', 'sheep', 'bird',
    'frisbee',
})

OUTDOOR_EXCLUDED_LABELS = frozenset(
    {
        cls.replace('_', ' ') for cls in OUTDOOR_EXCLUDED_COCO_CLASSES
    }
    | {
        PORTUGUESE[cls].casefold()
        for cls in OUTDOOR_EXCLUDED_COCO_CLASSES
        if cls in PORTUGUESE
    }
    | {
        'aviao', 'semaforo', 'hidrante', 'parquimetro',
        'barco', 'trem', 'onibus', 'caminhao', 'carro', 'moto',
        'prancha', 'esquis', 'snowboard', 'pipa',
        'girafa', 'elefante', 'zebra', 'urso', 'cavalo', 'vaca', 'ovelha', 'passaro',
        'frisbee',
    }
)


def is_indoor_assistive_label(label, class_name=None) -> bool:
    """Return False for outdoor-only COCO classes impossible inside indoor rooms."""
    import unicodedata

    if class_name is not None:
        raw_cls = str(class_name).strip().casefold().replace(' ', '_')
        if raw_cls in OUTDOOR_EXCLUDED_COCO_CLASSES:
            return False
    raw = str(label or '').strip().casefold()
    if not raw:
        return False
    if raw in OUTDOOR_EXCLUDED_LABELS or raw.replace(' ', '_') in OUTDOOR_EXCLUDED_COCO_CLASSES:
        return False
    folded = ''.join(
        ch for ch in unicodedata.normalize('NFD', raw)
        if unicodedata.category(ch) != 'Mn'
    )
    folded = ' '.join(folded.replace('_', ' ').split())
    if folded in OUTDOOR_EXCLUDED_LABELS or folded.replace(' ', '_') in OUTDOOR_EXCLUDED_COCO_CLASSES:
        return False
    return True


def _resolve_threshold(threshold, default=.65):
    if threshold is not None:
        return float(threshold)
    raw = os.getenv('NARA_DETECTOR_THRESHOLD', '').strip()
    if raw:
        try:
            value = float(raw)
            if 0. < value < 1.:
                return value
        except ValueError:
            pass
    return default


class ObjectDetector(Protocol):
    status: dict
    def detect(self, rgb: np.ndarray) -> list[dict]: ...


class YoloXDetector:
    def __init__(self, path=None, threshold=None):
        self.path=Path(path or os.getenv('NARA_DETECTOR_MODEL',str(Path(__file__).resolve().parents[3]/'models/yolox_s.onnx')))
        self.threshold=_resolve_threshold(threshold);self.net=None
        self.status={'backend':'opencv_dnn_yolox','model':self.path.name,'state':'waiting',
                     'classes':len(COCO),'threshold':self.threshold}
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


from nara_open_vocab_perception import OPEN_VOCAB_PORTUGUESE, WHEELCHAIR_OPEN_VOCAB  # noqa: E402


def create_object_detector(env=None, *, threshold=None):
    """Factory selecting legacy YoloXDetector (default) or OpenVocabSegDetector.

    Controlled by ``NARA_DETECTOR_BACKEND``:
    - unset / ``yolox``: backward-compatible ``YoloXDetector`` (default)
    - ``yoloe`` / ``yoloworld`` / ``yolo11`` / ``yolo11_seg`` / ``auto``:
      ``OpenVocabSegDetector`` with strict offline weight check and automatic
      clean fallback to ``YoloXDetector`` when weights are absent.
    """
    env_map = os.environ if env is None else env
    backend = str(env_map.get('NARA_DETECTOR_BACKEND', 'yolox') or 'yolox').strip().lower()
    yolox_model = str(env_map.get('NARA_DETECTOR_MODEL', '') or '').strip() or None
    open_vocab_weights = str(env_map.get('NARA_OPEN_VOCAB_WEIGHTS', '') or '').strip() or None

    resolved_threshold = threshold
    if resolved_threshold is None and env is not None:
        raw_t = (
            str(env_map.get('NARA_OPEN_VOCAB_THRESHOLD', '') or '').strip()
            if backend != 'yolox'
            else ''
        ) or str(env_map.get('NARA_DETECTOR_THRESHOLD', '') or '').strip()
        if raw_t:
            try:
                val = float(raw_t)
                if 0.0 < val < 1.0:
                    resolved_threshold = val
            except ValueError:
                pass

    if backend == 'yolox':
        if yolox_model is None and resolved_threshold is None:
            return YoloXDetector()
        return YoloXDetector(path=yolox_model, threshold=resolved_threshold)

    if backend in {'yoloe', 'yoloworld', 'yolo11', 'yolo11_seg', 'auto', 'open_vocab'}:
        from nara_open_vocab_perception import OpenVocabSegDetector

        norm_backend = 'auto' if backend == 'open_vocab' else backend
        return OpenVocabSegDetector(
            backend=norm_backend,
            weights=open_vocab_weights,
            threshold=resolved_threshold,
            yolox_path=yolox_model,
        )

    detector = YoloXDetector(path=yolox_model, threshold=resolved_threshold)
    detector.status['requested_backend'] = backend
    return detector

