"""Open-vocabulary segmentation perception and sensor-frame RGB-D geometric fusion.

Extends legacy closed-set COCO detection with:
1. ``OpenVocabSegDetector`` supporting YOLOE-11s-seg (``ultralytics.YOLOE``),
   YOLO-World (``ultralytics.YOLOWorld``), and YOLO11/YOLO11-seg
   (``ultralytics.YOLO``) with strict offline weight checks and clean automatic
   fallback to ``YoloXDetector`` (zero network downloads).
2. Pure sensor-frame RGB-D geometric fusion primitives (world/base Z-up frame)
   for accessibility ramps (NBR 9050 8.33% grade check), elevated slender
   handrails (rejecting solid walls/tabletops), mask-interior depth statistics,
   and multi-modal hypothesis fusion (narrow doors < 0.80 m, glass doors,
   person-near-doorway proximity).

All outputs are perception hypotheses and NEVER authorize robot motion
(``authorizes_motion=False`` invariant). No simulator names, fixture IDs, or
world coordinates are referenced anywhere in this module.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
import time
from typing import Any, Sequence

import cv2
import numpy as np

from nara_mapping import project_pixels

NBR9050_MAX_SLOPE_PCT: float = 8.33
MIN_WHEELCHAIR_DOOR_WIDTH_M: float = 0.80

WHEELCHAIR_OPEN_VOCAB: tuple[str, ...] = (
    'door',
    'glass door',
    'door handle',
    'handrail',
    'ramp',
    'person',
    'wheelchair',
    'table',
    'desk',
    'chair',
    'bench',
    'sofa',
    'sink',
    'refrigerator',
    'microwave',
    'whiteboard',
    'monitor',
    'trash bin',
    'traffic cone',
    'cardboard box',
    'fire extinguisher',
    'elevator door',
)

OPEN_VOCAB_PORTUGUESE: dict[str, str] = {
    'door': 'porta',
    'glass door': 'porta de vidro',
    'glass_door': 'porta de vidro',
    'sliding door': 'porta de correr',
    'sliding_door': 'porta de correr',
    'automatic door': 'porta automática',
    'automatic_door': 'porta automática',
    'door handle': 'maçaneta',
    'door_handle': 'maçaneta',
    'handrail': 'corrimão',
    'ramp': 'rampa',
    'wheelchair ramp': 'rampa',
    'wheelchair_ramp': 'rampa',
    'person': 'pessoa',
    'wheelchair': 'cadeira de rodas',
    'table': 'mesa',
    'dining table': 'mesa',
    'dining_table': 'mesa',
    'desk': 'escrivaninha',
    'chair': 'cadeira',
    'bench': 'banco',
    'sofa': 'sofá',
    'couch': 'sofá',
    'sink': 'pia',
    'refrigerator': 'geladeira',
    'microwave': 'micro-ondas',
    'whiteboard': 'quadro branco',
    'monitor': 'monitor',
    'tv': 'monitor',
    'trash bin': 'lixeira',
    'trash_bin': 'lixeira',
    'trash can': 'lixeira',
    'trash_can': 'lixeira',
    'traffic cone': 'cone',
    'traffic_cone': 'cone',
    'cone': 'cone',
    'cardboard box': 'caixa',
    'cardboard_box': 'caixa',
    'box': 'caixa',
    'fire extinguisher': 'extintor de incêndio',
    'fire_extinguisher': 'extintor de incêndio',
    'elevator door': 'porta de elevador',
    'elevator_door': 'porta de elevador',
}

# Public PT-BR lookup map for open-vocabulary perception callers.
PORTUGUESE: dict[str, str] = dict(OPEN_VOCAB_PORTUGUESE)

_GLASS_DOOR_CLASSES = frozenset({'glass_door', 'glass door', 'porta de vidro', 'glass_sliding'})
_PERSON_CLASSES = frozenset({
    'person', 'people', 'human', 'humans', 'pedestrian', 'pedestrians',
    'pessoa', 'pessoas', 'humano', 'humanos', 'pedestre', 'pedestres',
})
_RAMP_CLASSES = frozenset({'ramp', 'wheelchair_ramp', 'wheelchair ramp', 'rampa'})
_HANDRAIL_CLASSES = frozenset({'handrail', 'corrimão', 'corrimao'})


def _normalize_class_name(raw: str) -> str:
    return '_'.join(str(raw or '').strip().lower().replace('-', '_').split())


def translate_open_vocab_label(raw_label: str) -> tuple[str, str]:
    """Return ``(pt_br_label, canonical_class_name)`` without external lookups."""
    text = ' '.join(str(raw_label or '').strip().split())
    low = text.lower()
    canonical = _normalize_class_name(low)
    if low in OPEN_VOCAB_PORTUGUESE:
        return OPEN_VOCAB_PORTUGUESE[low], canonical
    if canonical in OPEN_VOCAB_PORTUGUESE:
        return OPEN_VOCAB_PORTUGUESE[canonical], canonical
    try:
        from nara_object_detector import PORTUGUESE as coco_pt
        if canonical in coco_pt:
            return coco_pt[canonical], canonical
        if low in coco_pt:
            return coco_pt[low], canonical
    except ImportError:
        pass
    return (low.replace('_', ' ') if low else 'objeto'), (canonical or 'object')


def _default_models_dir() -> Path:
    return Path(__file__).resolve().parents[3] / 'models'


def _resolve_threshold(threshold: float | None, default: float = 0.45) -> float:
    if threshold is not None:
        return float(threshold)
    raw = os.getenv('NARA_OPEN_VOCAB_THRESHOLD', '').strip() or os.getenv('NARA_DETECTOR_THRESHOLD', '').strip()
    if raw:
        try:
            value = float(raw)
            if 0.0 < value < 1.0:
                return value
        except ValueError:
            pass
    return default


def resolve_binary_mask(mask: Any, height: int, width: int) -> np.ndarray | None:
    """Decode a binary array or normalized/pixel polygon into an ``(H, W)`` bool mask."""
    if mask is None or height <= 0 or width <= 0:
        return None
    if isinstance(mask, dict):
        if 'data' in mask:
            return resolve_binary_mask(mask['data'], height, width)
        if 'polygon' in mask:
            return resolve_binary_mask(mask['polygon'], height, width)
        return None
    if isinstance(mask, np.ndarray) and mask.ndim == 2 and mask.shape[0] >= 2 and mask.shape[1] >= 2:
        # Distinguish a 2D image mask from an (N, 2) polygon array.
        if mask.shape[1] != 2 or mask.dtype == np.bool_ or mask.shape == (height, width):
            binary = (mask > 0.5).astype(np.uint8) if np.issubdtype(mask.dtype, np.floating) else (mask > 0).astype(np.uint8)
            if binary.shape != (height, width):
                binary = cv2.resize(binary, (width, height), interpolation=cv2.INTER_NEAREST)
            out = binary.astype(bool)
            return out if out.any() else None
    try:
        poly = np.asarray(mask, dtype=float)
    except (TypeError, ValueError):
        return None
    if poly.ndim != 2 or poly.shape[1] != 2 or len(poly) < 3 or not np.isfinite(poly).all():
        return None
    if float(poly.max()) <= 1.01 and float(poly.min()) >= -0.01:
        pts = np.column_stack((
            np.clip(poly[:, 0], 0.0, 1.0) * (width - 1),
            np.clip(poly[:, 1], 0.0, 1.0) * (height - 1),
        ))
    else:
        pts = np.column_stack((
            np.clip(poly[:, 0], 0.0, width - 1),
            np.clip(poly[:, 1], 0.0, height - 1),
        ))
    canvas = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(canvas, [np.rint(pts).astype(np.int32)], 1)
    out = canvas.astype(bool)
    return out if out.any() else None


def _mask_to_normalized_polygon(binary_mask: np.ndarray, *, max_points: int = 48) -> list[list[float]] | None:
    if binary_mask is None or binary_mask.ndim != 2 or not binary_mask.any():
        return None
    h, w = binary_mask.shape
    contours, _ = cv2.findContours(binary_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    if len(largest) < 3:
        return None
    epsilon = 0.008 * cv2.arcLength(largest, True)
    approx = cv2.approxPolyDP(largest, epsilon, True).reshape(-1, 2)
    if len(approx) < 3:
        approx = largest.reshape(-1, 2)
    if len(approx) > max_points:
        step = max(1, len(approx) // max_points)
        approx = approx[::step]
    return [[round(float(x) / w, 4), round(float(y) / h, 4)] for x, y in approx]


class OpenVocabSegDetector:
    """Open-vocabulary / segmentation object detector with strict offline fallback.

    Conforms to ``nara_object_detector.ObjectDetector`` (``.status`` dict and
    ``.detect(rgb) -> list[dict]``). Never downloads model weights over the
    network: local weights must exist on disk before any Ultralytics loader is
    invoked, falling back cleanly to ``YoloXDetector`` otherwise.
    """

    SUPPORTED_BACKENDS = frozenset({'yoloe', 'yoloworld', 'yolo11_seg', 'yolo11', 'auto'})

    def __init__(
        self,
        backend: str = 'auto',
        weights: str | Path | None = None,
        *,
        vocab: Sequence[str] = WHEELCHAIR_OPEN_VOCAB,
        threshold: float | None = None,
        imgsz: int = 640,
        max_det: int = 16,
        fallback_to_yolox: bool = True,
        yolox_path: str | Path | None = None,
        device: str | None = None,
        models_dir: str | Path | None = None,
    ) -> None:
        req = str(backend or 'auto').strip().lower()
        self.requested_backend = req if req in self.SUPPORTED_BACKENDS else 'auto'
        self.vocab: tuple[str, ...] = tuple(str(v).strip() for v in vocab if str(v).strip()) or WHEELCHAIR_OPEN_VOCAB
        self.threshold = _resolve_threshold(threshold)
        self.imgsz = max(160, int(imgsz))
        self.max_det = max(1, int(max_det))
        self.fallback_to_yolox = bool(fallback_to_yolox)
        self.yolox_path = Path(yolox_path) if yolox_path is not None else None
        self.device = device
        self.models_dir = Path(models_dir) if models_dir is not None else _default_models_dir()

        raw_weights = weights if weights is not None else os.getenv('NARA_OPEN_VOCAB_WEIGHTS', '').strip()
        self.weights_path: Path | None = Path(raw_weights) if raw_weights else None

        self._model: Any = None
        self._active_backend: str | None = None
        self._active_model_name: str = self.weights_path.stem if self.weights_path is not None else self.requested_backend
        self._is_open_vocab: bool = self.requested_backend in {'yoloe', 'yoloworld'}
        self._fallback: Any = None
        self._initialized: bool = False

        self.status: dict[str, Any] = {
            'backend': f'open_vocab_{self.requested_backend}',
            'requested_backend': self.requested_backend,
            'active_backend': None,
            'model': self._active_model_name,
            'state': 'waiting',
            'classes': len(self.vocab),
            'open_vocab': self._is_open_vocab,
            'fallback_active': False,
            'fallback_reason': None,
            'threshold': self.threshold,
            'error': None,
        }

    def _candidate_specs(self) -> list[tuple[str, Path]]:
        if self.weights_path is not None:
            stem_low = self.weights_path.stem.lower()
            if self.requested_backend != 'auto':
                return [(self.requested_backend, self.weights_path)]
            if 'yoloe' in stem_low:
                return [('yoloe', self.weights_path)]
            if 'world' in stem_low:
                return [('yoloworld', self.weights_path)]
            if 'seg' in stem_low:
                return [('yolo11_seg', self.weights_path)]
            return [('yolo11', self.weights_path)]

        mdir = self.models_dir
        if self.requested_backend == 'yoloe':
            return [
                ('yoloe', mdir / 'yoloe-11s-seg.engine'),
                ('yoloe', mdir / 'yoloe-11s-seg.onnx'),
                ('yoloe', mdir / 'yoloe-11s-seg.pt'),
            ]
        if self.requested_backend == 'yoloworld':
            return [
                ('yoloworld', mdir / 'yolov8s-worldv2.engine'),
                ('yoloworld', mdir / 'yolov8s-worldv2.onnx'),
                ('yoloworld', mdir / 'yolov8s-worldv2.pt'),
                ('yoloworld', mdir / 'yolov8s-world.pt'),
            ]
        if self.requested_backend == 'yolo11_seg':
            return [
                ('yolo11_seg', mdir / 'yolo11s-seg.engine'),
                ('yolo11_seg', mdir / 'yolo11s-seg.onnx'),
                ('yolo11_seg', mdir / 'yolo11s-seg.pt'),
                ('yolo11_seg', mdir / 'yolo11n-seg.pt'),
            ]
        if self.requested_backend == 'yolo11':
            return [
                ('yolo11', mdir / 'yolo11s-seg.pt'),
                ('yolo11', mdir / 'yolo11n.pt'),
            ]
        # auto: prefer pre-baked TensorRT/ONNX/PT open-vocab weights if locally present.
        return [
            ('yoloe', mdir / 'yoloe-11s-seg.engine'),
            ('yoloe', mdir / 'yoloe-11s-seg.onnx'),
            ('yoloe', mdir / 'yoloe-11s-seg.pt'),
            ('yoloworld', mdir / 'yolov8s-worldv2.engine'),
            ('yoloworld', mdir / 'yolov8s-worldv2.pt'),
            ('yolo11_seg', mdir / 'yolo11s-seg.pt'),
        ]

    def _activate_yolox_fallback(self, reason: str) -> None:
        self._initialized = True
        self._model = None
        if not self.fallback_to_yolox:
            self._fallback = None
            self._active_backend = None
            self._is_open_vocab = False
            self.status.update(
                state='unavailable',
                active_backend=None,
                open_vocab=False,
                fallback_active=False,
                fallback_reason=reason,
                error=reason,
            )
            return
        from nara_object_detector import YoloXDetector

        self._fallback = YoloXDetector(path=self.yolox_path)
        self._active_backend = 'opencv_dnn_yolox'
        self._active_model_name = self._fallback.path.name
        self._is_open_vocab = False
        self.status.update(
            backend='opencv_dnn_yolox',
            active_backend='opencv_dnn_yolox',
            model=self._fallback.path.name,
            open_vocab=False,
            fallback_active=True,
            fallback_reason=reason,
            classes=self._fallback.status.get('classes', 80),
            error=None,
        )

    def _ensure_loaded(self) -> None:
        if self._initialized:
            return
        specs = self._candidate_specs()
        existing = [(kind, path) for kind, path in specs if path.is_file()]
        if not existing:
            checked = ', '.join(p.name for _, p in specs[:4])
            self._activate_yolox_fallback(f'Pesos locais ausentes ({checked}); nenhum download em modo offline')
            return

        try:
            import ultralytics
        except ImportError as exc:
            self._activate_yolox_fallback(f'ultralytics indisponível: {exc}')
            return

        last_reason = 'Nenhum backend compatível disponível'
        for kind, weight_path in existing:
            loader_name = {
                'yoloe': 'YOLOE',
                'yoloworld': 'YOLOWorld',
                'yolo11_seg': 'YOLO',
                'yolo11': 'YOLO',
            }[kind]
            loader = getattr(ultralytics, loader_name, None)
            if loader is None:
                last_reason = (
                    f'ultralytics.{loader_name} indisponível na versão '
                    f'{getattr(ultralytics, "__version__", "desconhecida")}'
                )
                continue
            try:
                model = loader(str(weight_path))
                if kind in {'yoloe', 'yoloworld'} and weight_path.suffix.lower() == '.pt':
                    classes = list(self.vocab)
                    if hasattr(model, 'set_classes'):
                        if kind == 'yoloe' and hasattr(model, 'get_text_pe'):
                            text_pe = model.get_text_pe(classes)
                            model.set_classes(classes, text_pe)
                        else:
                            model.set_classes(classes)
                if weight_path.suffix.lower() == '.pt' and hasattr(model, 'add_callback'):
                    try:
                        from nara_inference_budget import configure_detector
                        model = configure_detector(model)
                    except Exception:
                        pass
                self._model = model
                self._active_backend = kind
                self._active_model_name = weight_path.stem
                self._is_open_vocab = kind in {'yoloe', 'yoloworld'}
                self._fallback = None
                self._initialized = True
                self.status.update(
                    backend=f'ultralytics_{kind}',
                    active_backend=kind,
                    model=self._active_model_name,
                    weights=str(weight_path),
                    state='ready',
                    open_vocab=self._is_open_vocab,
                    fallback_active=False,
                    fallback_reason=None,
                    classes=len(self.vocab) if self._is_open_vocab else len(getattr(model, 'names', {}) or {}),
                    error=None,
                )
                return
            except Exception as exc:
                last_reason = f'{loader_name}({weight_path.name}): {type(exc).__name__}: {str(exc)[:140]}'

        self._activate_yolox_fallback(last_reason)

    @staticmethod
    def _extract_result_masks(result: Any, height: int, width: int, count: int) -> tuple[list[np.ndarray | None], list[list[list[float]] | None]]:
        binary_masks: list[np.ndarray | None] = [None] * count
        polygons: list[list[list[float]] | None] = [None] * count
        masks_obj = getattr(result, 'masks', None)
        if masks_obj is None or count <= 0:
            return binary_masks, polygons

        raw_data = getattr(masks_obj, 'data', None)
        if raw_data is not None:
            arr = raw_data.detach().cpu().numpy() if hasattr(raw_data, 'detach') else np.asarray(raw_data)
            if arr.ndim == 3:
                for idx in range(min(count, arr.shape[0])):
                    resolved = resolve_binary_mask(arr[idx], height, width)
                    binary_masks[idx] = resolved
                    if resolved is not None:
                        polygons[idx] = _mask_to_normalized_polygon(resolved)

        raw_xyn = getattr(masks_obj, 'xyn', None)
        if raw_xyn is not None:
            for idx in range(min(count, len(raw_xyn))):
                poly = np.asarray(raw_xyn[idx], dtype=float)
                if poly.ndim == 2 and poly.shape[1] == 2 and len(poly) >= 3 and np.isfinite(poly).all():
                    clipped = np.clip(poly, 0.0, 1.0)
                    polygons[idx] = [[round(float(x), 4), round(float(y), 4)] for x, y in clipped]
                    if binary_masks[idx] is None:
                        binary_masks[idx] = resolve_binary_mask(clipped, height, width)
        return binary_masks, polygons

    def detect(self, rgb: np.ndarray) -> list[dict[str, Any]]:
        started = time.monotonic()
        self._ensure_loaded()

        if self._fallback is not None:
            raw_proposals = self._fallback.detect(rgb)
            latency_ms = round((time.monotonic() - started) * 1000.0, 2)
            fb_state = self._fallback.status.get('state', 'unavailable')
            proposals: list[dict[str, Any]] = []
            for item in raw_proposals:
                proposals.append({
                    **item,
                    'open_vocab': False,
                    'authorizes_motion': False,
                })
            self.status.update(
                state=fb_state,
                detections=len(proposals),
                latency_ms=latency_ms,
                error=self._fallback.status.get('error'),
            )
            return proposals

        if self._model is None:
            return []

        try:
            h, w = rgb.shape[:2]
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            predict_kwargs: dict[str, Any] = {
                'conf': self.threshold,
                'imgsz': self.imgsz,
                'max_det': self.max_det,
                'verbose': False,
            }
            if self.device is not None:
                predict_kwargs['device'] = self.device
            results = self._model.predict(bgr, **predict_kwargs)
            names = getattr(self._model, 'names', None)

            proposals = []
            for result in results or ():
                boxes = getattr(result, 'boxes', None)
                if boxes is None or len(boxes) == 0:
                    continue
                res_names = getattr(result, 'names', None) or names or {}
                binary_masks, polygons = self._extract_result_masks(result, h, w, len(boxes))
                for idx, box in enumerate(boxes):
                    xyxy_raw = box.xyxy[0]
                    xyxy = xyxy_raw.detach().cpu().tolist() if hasattr(xyxy_raw, 'detach') else np.asarray(xyxy_raw).tolist()
                    l, t, r, b = (
                        float(np.clip(xyxy[0] / w, 0.0, 1.0)),
                        float(np.clip(xyxy[1] / h, 0.0, 1.0)),
                        float(np.clip(xyxy[2] / w, 0.0, 1.0)),
                        float(np.clip(xyxy[3] / h, 0.0, 1.0)),
                    )
                    if l >= r or t >= b:
                        continue
                    cls_id = int(box.cls.item()) if hasattr(box.cls, 'item') else int(np.asarray(box.cls).ravel()[0])
                    conf = float(box.conf.item()) if hasattr(box.conf, 'item') else float(np.asarray(box.conf).ravel()[0])
                    if isinstance(res_names, dict):
                        raw_name = str(res_names.get(cls_id, f'class_{cls_id}'))
                    elif isinstance(res_names, (list, tuple)) and 0 <= cls_id < len(res_names):
                        raw_name = str(res_names[cls_id])
                    elif 0 <= cls_id < len(self.vocab):
                        raw_name = self.vocab[cls_id]
                    else:
                        raw_name = f'class_{cls_id}'

                    pt_label, canonical = translate_open_vocab_label(raw_name)
                    entry: dict[str, Any] = {
                        'label': pt_label,
                        'class_name': canonical,
                        'bbox': [round(l, 5), round(t, 5), round(r, 5), round(b, 5)],
                        'score': round(conf, 4),
                        'source': 'open_vocab_seg' if (self._is_open_vocab or binary_masks[idx] is not None) else 'detector',
                        'detector_model': self._active_model_name,
                        'open_vocab': self._is_open_vocab,
                        'authorizes_motion': False,
                    }
                    if binary_masks[idx] is not None:
                        entry['mask'] = binary_masks[idx]
                    if polygons[idx] is not None:
                        entry['mask_polygon'] = polygons[idx]
                    proposals.append(entry)

            proposals.sort(key=lambda p: p['score'], reverse=True)
            proposals = proposals[:self.max_det]
            self.status.update(
                state='ready',
                detections=len(proposals),
                latency_ms=round((time.monotonic() - started) * 1000.0, 2),
                error=None,
            )
            return proposals
        except Exception as exc:
            self.status.update(
                state='unavailable',
                latency_ms=round((time.monotonic() - started) * 1000.0, 2),
                error=f'{type(exc).__name__}: {str(exc)[:160]}',
            )
            return []


# ---------------------------------------------------------------------------
# Pure Sensor-Frame RGB-D Geometric Fusion Primitives (Z-up world/base frame)
# ---------------------------------------------------------------------------

def _valid_calibration(depth: np.ndarray, k: np.ndarray, transform: np.ndarray) -> bool:
    if depth is None or k is None or transform is None:
        return False
    if not isinstance(depth, np.ndarray) or depth.ndim != 2 or min(depth.shape) < 8:
        return False
    k_arr = np.asarray(k, dtype=float)
    tf_arr = np.asarray(transform, dtype=float)
    if k_arr.shape != (3, 3) or tf_arr.shape != (4, 4):
        return False
    if not (np.isfinite(k_arr).all() and np.isfinite(tf_arr).all()):
        return False
    return k_arr[0, 0] > 0.0 and k_arr[1, 1] > 0.0


def _project_world_points_to_bbox(
    points_3d: np.ndarray,
    k: np.ndarray,
    transform: np.ndarray,
    width: int,
    height: int,
) -> list[float] | None:
    try:
        inv_tf = np.linalg.inv(np.asarray(transform, dtype=float))
    except np.linalg.LinAlgError:
        return None
    pts = np.asarray(points_3d, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) == 0:
        return None
    cam = (np.column_stack((pts, np.ones(len(pts)))) @ inv_tf.T)[:, :3]
    in_front = np.isfinite(cam).all(axis=1) & (cam[:, 2] > 0.15)
    if not in_front.any():
        return None
    cam = cam[in_front]
    uv = (cam @ np.asarray(k, dtype=float).T)
    uv = uv[:, :2] / uv[:, 2, None]
    u_lo, v_lo = np.percentile(uv, 2, axis=0)
    u_hi, v_hi = np.percentile(uv, 98, axis=0)
    bbox = np.clip([u_lo / width, v_lo / height, u_hi / width, v_hi / height], 0.0, 1.0)
    if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
        return None
    return [round(float(v), 4) for v in bbox]


def mask_depth_statistics(
    depth: np.ndarray,
    bbox: Sequence[float],
    mask: Any = None,
    *,
    min_depth_m: float = 0.25,
    max_depth_m: float = 8.0,
) -> dict[str, Any]:
    """Compare mask-interior median depth & foreground purity against raw bbox depth."""
    empty: dict[str, Any] = {
        'used_mask': False,
        'bbox_pixel_count': 0,
        'bbox_median_depth_m': None,
        'bbox_iqr_m': None,
        'bbox_std_m': None,
        'bbox_bg_bleed_ratio': None,
        'bbox_foreground_purity': None,
        'mask_pixel_count': 0,
        'mask_median_depth_m': None,
        'mask_iqr_m': None,
        'mask_std_m': None,
        'mask_bg_bleed_ratio': None,
        'mask_foreground_purity': None,
        'depth_shift_m': None,
        'iqr_reduction_m': None,
        'selected_depth_m': None,
    }
    if depth is None or not isinstance(depth, np.ndarray) or depth.ndim != 2 or len(bbox) != 4:
        return empty
    try:
        l, t, r, b = map(float, bbox)
    except (TypeError, ValueError):
        return empty
    if not (all(math.isfinite(v) for v in (l, t, r, b)) and 0.0 <= l < r <= 1.0 and 0.0 <= t < b <= 1.0):
        return empty

    h, w = depth.shape
    x0 = max(0, int(math.floor(l * w)))
    y0 = max(0, int(math.floor(t * h)))
    x1 = min(w, max(x0 + 1, int(math.ceil(r * w))))
    y1 = min(h, max(y0 + 1, int(math.ceil(b * h))))
    roi = np.asarray(depth[y0:y1, x0:x1], dtype=float)
    valid_roi = np.isfinite(roi) & (roi >= min_depth_m) & (roi <= max_depth_m)
    bbox_vals = roi[valid_roi]

    resolved_mask = resolve_binary_mask(mask, h, w) if mask is not None else None
    mask_vals = np.array([], dtype=float)
    if resolved_mask is not None:
        valid_full = np.isfinite(depth) & (depth >= min_depth_m) & (depth <= max_depth_m)
        mask_vals = np.asarray(depth[resolved_mask & valid_full], dtype=float)

    if bbox_vals.size == 0 and mask_vals.size == 0:
        return empty

    result = dict(empty)
    if mask_vals.size > 0:
        fg_ref = float(np.median(mask_vals))
        m_p25, m_p75 = np.percentile(mask_vals, [25, 75])
        m_iqr = float(m_p75 - m_p25)
        m_std = float(np.std(mask_vals))
        tol = max(0.15, 0.05 * fg_ref)
        m_bleed = float(np.mean(np.abs(mask_vals - fg_ref) > tol))
        result.update(
            used_mask=True,
            mask_pixel_count=int(mask_vals.size),
            mask_median_depth_m=round(fg_ref, 4),
            mask_iqr_m=round(m_iqr, 4),
            mask_std_m=round(m_std, 4),
            mask_bg_bleed_ratio=round(m_bleed, 4),
            mask_foreground_purity=round(1.0 - m_bleed, 4),
            selected_depth_m=round(fg_ref, 4),
        )
    else:
        fg_ref = float(np.percentile(bbox_vals, 25))

    if bbox_vals.size > 0:
        b_med = float(np.median(bbox_vals))
        b_p25, b_p75 = np.percentile(bbox_vals, [25, 75])
        b_iqr = float(b_p75 - b_p25)
        b_std = float(np.std(bbox_vals))
        tol = max(0.15, 0.05 * fg_ref)
        b_bleed = float(np.mean((bbox_vals - fg_ref) > tol))
        result.update(
            bbox_pixel_count=int(bbox_vals.size),
            bbox_median_depth_m=round(b_med, 4),
            bbox_iqr_m=round(b_iqr, 4),
            bbox_std_m=round(b_std, 4),
            bbox_bg_bleed_ratio=round(b_bleed, 4),
            bbox_foreground_purity=round(1.0 - b_bleed, 4),
        )
        if not result['used_mask']:
            result['selected_depth_m'] = round(b_med, 4)
        else:
            result['depth_shift_m'] = round(abs(b_med - result['mask_median_depth_m']), 4)
            result['iqr_reduction_m'] = round(b_iqr - result['mask_iqr_m'], 4)

    return result


def _fit_trimmed_plane_svd(points: np.ndarray, *, trim_fraction: float = 0.10) -> tuple[np.ndarray, float, np.ndarray]:
    """Fit unit normal (pointing +Z) and offset ``d`` where ``n @ p + d = 0``."""
    centroid = np.mean(points, axis=0)
    centered = points - centroid
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    normal = vt[-1].astype(float)
    norm = float(np.linalg.norm(normal))
    if norm < 1e-12:
        return np.array([0.0, 0.0, 1.0]), -float(centroid[2]), np.zeros(len(points))
    normal /= norm
    if normal[2] < 0.0:
        normal = -normal
    offset = -float(normal @ centroid)
    residuals = np.abs(points @ normal + offset)

    if trim_fraction > 0.0 and len(points) >= 20:
        keep_count = max(12, int(math.floor(len(points) * (1.0 - trim_fraction))))
        keep_idx = np.argsort(residuals)[:keep_count]
        trimmed = points[keep_idx]
        centroid = np.mean(trimmed, axis=0)
        _, _, vt = np.linalg.svd(trimmed - centroid, full_matrices=False)
        normal = vt[-1].astype(float)
        norm = float(np.linalg.norm(normal))
        if norm >= 1e-12:
            normal /= norm
            if normal[2] < 0.0:
                normal = -normal
            offset = -float(normal @ centroid)
            residuals = np.abs(points @ normal + offset)
    return normal, offset, residuals


def detect_ramp_plane_rgbd(
    depth: np.ndarray,
    k: np.ndarray,
    transform: np.ndarray,
    *,
    max_range_m: float = 5.0,
    min_slope_pct: float = 3.0,
    max_slope_deg: float = 30.0,
    nbr9050_max_pct: float = NBR9050_MAX_SLOPE_PCT,
    min_inliers: int = 40,
    min_span_m: float = 0.45,
    inlier_tol_m: float = 0.025,
    min_z_m: float = -0.65,
    max_z_m: float = 0.85,
) -> dict[str, Any] | None:
    """Detect an ascending or descending ramp plane in Z-up world/base frame.

    Uses deterministic RANSAC + trimmed SVD + local surface normal corroboration
    on low-elevation RGB-D points (``-0.65 <= z <= 0.85 m``, excluding the
    ``|z| < 0.02 m`` flat-floor deadband), checks NBR 9050 maximum grade (8.33%)
    on both ascending and descending slopes, and strictly rejects flat floors
    (< 3.0%), vertical walls (> 30 deg), and discontinuous floor-to-wall bridges.
    """
    if not _valid_calibration(depth, k, transform):
        return None
    h, w = depth.shape
    k_arr = np.asarray(k, dtype=float)
    tf_arr = np.asarray(transform, dtype=float)

    stride = max(1, int(round(max(h, w) / 200)))
    vv, uu = np.mgrid[0:h:stride, 0:w:stride]
    z_opt = np.asarray(depth[vv, uu], dtype=float)
    hs, ws = z_opt.shape
    valid = np.isfinite(z_opt) & (z_opt >= 0.25) & (z_opt <= float(max_range_m))
    if int(np.count_nonzero(valid)) < min_inliers:
        return None

    pts_grid = np.full((hs, ws, 3), np.nan, dtype=float)
    pts_grid[valid] = project_pixels(uu[valid].astype(float), vv[valid].astype(float), z_opt[valid], k_arr, tf_arr)

    # Estimate local surface normals via wide finite differences (robust to sensor
    # noise) so vertical walls are excluded before RANSAC and floor-to-wall bridge
    # artifacts cannot pass as inclined planes.
    step = 2 if min(hs, ws) >= 24 else 1
    local_n_grid = np.full((hs, ws, 3), np.nan, dtype=float)
    if hs > 2 * step and ws > 2 * step:
        p_l = pts_grid[step:-step, :-2 * step]
        p_r = pts_grid[step:-step, 2 * step:]
        p_u = pts_grid[:-2 * step, step:-step]
        p_d = pts_grid[2 * step:, step:-step]
        d_c = z_opt[step:-step, step:-step]
        d_l = z_opt[step:-step, :-2 * step]
        d_r = z_opt[step:-step, 2 * step:]
        d_u = z_opt[:-2 * step, step:-step]
        d_d = z_opt[2 * step:, step:-step]
        ok_n = (
            valid[step:-step, step:-step]
            & valid[step:-step, :-2 * step]
            & valid[step:-step, 2 * step:]
            & valid[:-2 * step, step:-step]
            & valid[2 * step:, step:-step]
            & (np.abs(d_r - d_c) < 0.35)
            & (np.abs(d_l - d_c) < 0.35)
            & (np.abs(d_u - d_c) < 0.35)
            & (np.abs(d_d - d_c) < 0.35)
        )
        cross = np.cross(p_r - p_l, p_d - p_u)
        cnorm = np.linalg.norm(cross, axis=-1)
        ok_n &= np.isfinite(cnorm) & (cnorm > 1e-6)
        unit = np.zeros_like(cross)
        unit[ok_n] = cross[ok_n] / cnorm[ok_n, None]
        flip_n = ok_n & (unit[..., 2] < 0.0)
        unit[flip_n] = -unit[flip_n]
        sub_n = local_n_grid[step:-step, step:-step]
        sub_n[ok_n] = unit[ok_n]

    z_world = pts_grid[:, :, 2]
    has_ln = np.isfinite(local_n_grid[:, :, 2])
    # Reject vertical walls (local pitch > 38 deg) up front before RANSAC.
    non_wall = (~has_ln) | (local_n_grid[:, :, 2] >= math.cos(math.radians(38.0)))
    # Cover BOTH ascending (z >= +0.02 m) and descending (z <= -0.02 m down to min_z_m)
    # ramps while excluding the flat approach floor band around z = 0.0.
    low_grid_mask = (
        valid
        & np.isfinite(z_world)
        & (z_world >= float(min_z_m))
        & (z_world <= float(max_z_m))
        & (np.abs(z_world) >= 0.02)
        & non_wall
    )
    pts = pts_grid[low_grid_mask]
    d_low = z_opt[low_grid_mask]
    ln_low = local_n_grid[low_grid_mask]
    if len(pts) < min_inliers:
        return None

    # Deterministic subsample for RANSAC hypothesis scoring; full low-band points
    # are used for final trimmed SVD refinement and coherence checks.
    if len(pts) > 1800:
        sample_idx = np.linspace(0, len(pts) - 1, 1800).astype(int)
        pts_ransac = pts[sample_idx]
    else:
        pts_ransac = pts

    n_pts = len(pts_ransac)
    rng = np.random.default_rng(20260401)
    n_trials = 320
    triples = rng.integers(0, n_pts, size=(n_trials, 3))
    p0 = pts_ransac[triples[:, 0]]
    p1 = pts_ransac[triples[:, 1]]
    p2 = pts_ransac[triples[:, 2]]
    normals = np.cross(p1 - p0, p2 - p0)
    norms = np.linalg.norm(normals, axis=1)
    good = norms > 1e-4
    if not good.any():
        return None
    normals = normals[good] / norms[good, None]
    p0 = p0[good]
    flip = normals[:, 2] < 0.0
    normals[flip] = -normals[flip]

    horiz = np.hypot(normals[:, 0], normals[:, 1])
    nz = np.maximum(normals[:, 2], 1e-9)
    cand_slope_pct = 100.0 * horiz / nz
    cand_slope_deg = np.degrees(np.arctan2(horiz, nz))
    slope_ok = (cand_slope_pct >= min_slope_pct * 0.80) & (cand_slope_deg <= max_slope_deg + 2.0)
    if not slope_ok.any():
        return None

    normals = normals[slope_ok]
    p0 = p0[slope_ok]
    offsets = -np.einsum('ij,ij->i', normals, p0)

    # Vectorized point-to-plane distance scoring: shape (M, N_ransac)
    dists = np.abs(normals @ pts_ransac.T + offsets[:, None])
    inlier_counts = np.count_nonzero(dists <= inlier_tol_m, axis=1)
    order = np.argsort(inlier_counts)[::-1]

    # Validate top distinct candidate planes through trimmed SVD + 2D continuity.
    tested_normals: list[np.ndarray] = []
    best_ramp: dict[str, Any] | None = None
    best_score_key: tuple[int, float] | None = None

    for idx in order:
        if int(inlier_counts[idx]) < max(12, min_inliers // 3):
            break
        n_cand = normals[idx]
        if any(abs(float(n_cand @ prev)) > 0.995 for prev in tested_normals):
            continue
        tested_normals.append(n_cand)
        if len(tested_normals) > 10:
            break

        d_cand = float(offsets[idx])
        raw_inliers = np.abs(pts @ n_cand + d_cand) <= inlier_tol_m
        if int(np.count_nonzero(raw_inliers)) < min_inliers:
            continue

        n_ref, d_ref, _ = _fit_trimmed_plane_svd(pts[raw_inliers], trim_fraction=0.10)
        full_res = np.abs(pts @ n_ref + d_ref)
        inlier_mask = full_res <= inlier_tol_m
        inlier_count = int(np.count_nonzero(inlier_mask))
        if inlier_count < min_inliers:
            continue

        inlier_pts = pts[inlier_mask]
        inlier_depths = d_low[inlier_mask]
        inlier_ln = ln_low[inlier_mask]
        n_ref, d_ref, inlier_res = _fit_trimmed_plane_svd(inlier_pts, trim_fraction=0.10)
        horiz_ref = math.hypot(float(n_ref[0]), float(n_ref[1]))
        nz_ref = max(float(n_ref[2]), 1e-9)
        slope_deg = math.degrees(math.atan2(horiz_ref, nz_ref))
        slope_pct = 100.0 * horiz_ref / nz_ref

        if slope_pct < min_slope_pct or slope_deg > max_slope_deg:
            continue
        if float(np.percentile(inlier_res, 90)) > inlier_tol_m:
            continue

        # Verify inliers' own local surface normals corroborate the inclined plane
        # (rejects flat-floor + wall-edge artifacts whose local normals are 0 deg / 90 deg).
        valid_ln = np.isfinite(inlier_ln[:, 2])
        if int(np.count_nonzero(valid_ln)) >= max(12, min_inliers // 4):
            ln_v = inlier_ln[valid_ln]
            align = np.abs(ln_v @ n_ref)
            if float(np.median(align)) < math.cos(math.radians(8.0)):
                continue
            mean_ln = np.mean(ln_v, axis=0)
            ml_norm = float(np.linalg.norm(mean_ln))
            if ml_norm < 1e-6:
                continue
            mean_ln /= ml_norm
            if mean_ln[2] < 0.0:
                mean_ln = -mean_ln
            ln_slope_pct = 100.0 * math.hypot(float(mean_ln[0]), float(mean_ln[1])) / max(float(mean_ln[2]), 1e-9)
            if ln_slope_pct < min_slope_pct * 0.75:
                continue

        # Build local in-plane axes: uphill direction + horizontal cross-slope axis.
        uphill_xy = np.array([-n_ref[0], -n_ref[1], 0.0], dtype=float)
        xy_norm = float(np.linalg.norm(uphill_xy))
        if xy_norm < 1e-6:
            continue
        uphill_xy /= xy_norm
        u_axis = uphill_xy - float(uphill_xy @ n_ref) * n_ref
        u_axis /= max(float(np.linalg.norm(u_axis)), 1e-9)
        v_axis = np.cross(n_ref, u_axis)
        v_axis /= max(float(np.linalg.norm(v_axis)), 1e-9)

        centered = inlier_pts - np.mean(inlier_pts, axis=0)
        u_coord = centered @ u_axis
        v_coord = centered @ v_axis
        span_along = float(np.percentile(u_coord, 98) - np.percentile(u_coord, 2))
        span_cross = float(np.percentile(v_coord, 98) - np.percentile(v_coord, 2))
        rise_m = float(np.percentile(inlier_pts[:, 2], 95) - np.percentile(inlier_pts[:, 2], 5))
        if span_along < min_span_m or span_cross < 0.35 or rise_m < 0.035:
            continue

        # Continuity guard against floor + vertical-wall bridge planes:
        # 1) require continuous inlier population across 5 bins along the slope,
        # 2) require piecewise-consistent local grade across consecutive bins
        #    (a flat floor + vertical wall base has ~0% local slope on the floor
        #    bins and a sudden jump only at the wall corner).
        u_lo, u_hi = float(np.percentile(u_coord, 2)), float(np.percentile(u_coord, 98))
        bin_edges = np.linspace(u_lo, u_hi, 6)
        hist, _ = np.histogram(u_coord, bins=bin_edges)
        min_bin_pts = max(3, int(0.03 * inlier_count))
        populated_bins = int(np.count_nonzero(hist >= min_bin_pts))
        if populated_bins < 4 or int(hist[2]) < min_bin_pts:
            continue

        bin_u: list[float] = []
        bin_z: list[float] = []
        for b_idx in range(5):
            if b_idx < 4:
                in_b = (u_coord >= bin_edges[b_idx]) & (u_coord < bin_edges[b_idx + 1])
            else:
                in_b = (u_coord >= bin_edges[b_idx]) & (u_coord <= bin_edges[b_idx + 1])
            if int(np.count_nonzero(in_b)) >= min_bin_pts:
                bin_u.append(float(np.median(u_coord[in_b])))
                bin_z.append(float(np.median(inlier_pts[in_b, 2])))
        if len(bin_u) < 4:
            continue
        seg_consistent = 0
        seg_total = len(bin_u) - 1
        target_grade = slope_pct / 100.0
        for b_idx in range(seg_total):
            du_seg = bin_u[b_idx + 1] - bin_u[b_idx]
            if du_seg <= 1e-4:
                continue
            local_grade = (bin_z[b_idx + 1] - bin_z[b_idx]) / du_seg
            if local_grade >= max(0.018, 0.45 * target_grade) and local_grade <= max(0.65, 1.85 * target_grade):
                seg_consistent += 1
        if seg_consistent < max(3, seg_total - 1):
            continue

        # Also verify the plane normal isn't merely catching flat floor noise:
        # require strong linear correlation between u_coord and elevation z.
        u_std = float(np.std(u_coord))
        z_std = float(np.std(inlier_pts[:, 2]))
        if u_std < 1e-4 or z_std < 1e-4:
            continue
        corr = float(np.corrcoef(u_coord, inlier_pts[:, 2])[0, 1])
        if not math.isfinite(corr) or abs(corr) < 0.85:
            continue

        bbox = _project_world_points_to_bbox(inlier_pts, k_arr, tf_arr, w, h)
        if bbox is None:
            continue

        slope_pct_round = round(slope_pct, 2)
        cam_fwd_xy = np.array([float(tf_arr[0, 2]), float(tf_arr[1, 2])], dtype=float)
        cam_fwd_norm = float(np.linalg.norm(cam_fwd_xy))
        if cam_fwd_norm > 1e-6:
            cam_fwd_xy /= cam_fwd_norm
            is_descending = float(uphill_xy[:2] @ cam_fwd_xy) < 0.0
        else:
            is_descending = float(np.median(inlier_pts[:, 2])) < 0.0
        direction = 'descending' if is_descending else 'ascending'
        signed_slope_pct = round(-slope_pct if is_descending else slope_pct, 2)
        inlier_ratio = float(inlier_count) / float(len(pts))
        score = float(np.clip(0.55 + 0.35 * min(1.0, inlier_ratio * 2.0) + 0.10 * abs(corr), 0.0, 0.99))
        candidate = {
            'label': 'rampa',
            'class_name': 'ramp',
            'bbox': bbox,
            'depth_m': round(float(np.median(inlier_depths)), 3),
            'position': [round(float(v), 4) for v in np.median(inlier_pts, axis=0)],
            'slope_deg': round(slope_deg, 2),
            'slope_pct': slope_pct_round,
            'signed_slope_pct': signed_slope_pct,
            'direction': direction,
            'nbr9050_ok': bool(slope_pct_round <= float(nbr9050_max_pct)),
            'normal': [round(float(v), 4) for v in n_ref],
            'inlier_count': inlier_count,
            'inlier_ratio': round(inlier_ratio, 3),
            'span_m': round(span_along, 3),
            'width_m': round(span_cross, 3),
            'rise_m': round(rise_m, 3),
            'score': round(score, 4),
            'source': 'rgbd_geometric_fusion',
            'authorizes_motion': False,
        }
        key = (inlier_count, -float(np.median(inlier_res)))
        if best_score_key is None or key > best_score_key:
            best_score_key = key
            best_ramp = candidate

    return best_ramp


def _merge_colinear_rail_clusters(clusters: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Bridge thin vertical support posts / stereo NaN gaps along one 3D rail."""
    if len(clusters) <= 1:
        return clusters
    merged = [dict(c) for c in clusters]
    changed = True
    while changed:
        changed = False
        for i in range(len(merged)):
            for j in range(i + 1, len(merged)):
                a, b = merged[i], merged[j]
                axis_a = a['axis']
                axis_b = b['axis']
                if abs(float(axis_a @ axis_b)) < math.cos(math.radians(15.0)):
                    continue
                diff = b['mean'] - a['mean']
                perp = float(np.linalg.norm(diff - float(diff @ axis_a) * axis_a))
                if perp > 0.09:
                    continue
                # Check 3D end-to-end gap along axis_a.
                ta = (a['cloud'] - a['mean']) @ axis_a
                tb = (b['cloud'] - a['mean']) @ axis_a
                gap = max(float(tb.min() - ta.max()), float(ta.min() - tb.max()), 0.0)
                if gap > 0.30:
                    continue
                cloud = np.vstack((a['cloud'], b['cloud']))
                depths = np.concatenate((a['depths'], b['depths']))
                mean = np.mean(cloud, axis=0)
                _, _, vt = np.linalg.svd(cloud - mean, full_matrices=False)
                merged[i] = {'cloud': cloud, 'depths': depths, 'mean': mean, 'axis': vt[0]}
                merged.pop(j)
                changed = True
                break
            if changed:
                break
    return merged


def detect_handrails_rgbd(
    depth: np.ndarray,
    k: np.ndarray,
    transform: np.ndarray,
    *,
    min_height_m: float = 0.65,
    max_height_m: float = 1.10,
    min_span_m: float = 0.60,
    max_thickness_m: float = 0.14,
    max_range_m: float = 5.0,
) -> list[dict[str, Any]]:
    """Detect elevated continuous slender handrails in registered Z-up RGB-D.

    Rejects solid walls, half-walls, tall furniture, vertical posts, and wide
    tabletops using full-column vertical thickness + above/below depth-void
    corroboration and 3D PCA cross-sectional slenderness (``<= 0.14 m``).
    """
    if not _valid_calibration(depth, k, transform):
        return []
    h, w = depth.shape
    k_arr = np.asarray(k, dtype=float)
    tf_arr = np.asarray(transform, dtype=float)
    try:
        inv_tf = np.linalg.inv(tf_arr)
    except np.linalg.LinAlgError:
        return []

    stride = max(1, int(round(max(h, w) / 360)))
    vv, uu = np.mgrid[0:h:stride, 0:w:stride]
    depth_s = np.asarray(depth[vv, uu], dtype=float)
    hs, ws = depth_s.shape
    if hs < 10 or ws < 10:
        return []

    valid = np.isfinite(depth_s) & (depth_s >= 0.25) & (depth_s <= float(max_range_m))
    if int(np.count_nonzero(valid)) < 16:
        return []

    pts_s = np.full((hs, ws, 3), np.nan, dtype=float)
    pts_s[valid] = project_pixels(uu[valid].astype(float), vv[valid].astype(float), depth_s[valid], k_arr, tf_arr)
    z_world = pts_s[:, :, 2]

    in_band = valid & (z_world >= float(min_height_m)) & (z_world <= float(max_height_m))
    if int(np.count_nonzero(in_band)) < 12:
        return []

    # Vectorized vertical continuity map: True wherever adjacent rows break surface.
    d_pair_min = np.minimum(np.where(valid[:-1], depth_s[:-1], np.inf), np.where(valid[1:], depth_s[1:], np.inf))
    step_tol = np.maximum(0.035, 0.015 * np.where(np.isfinite(d_pair_min), d_pair_min, 1.0))
    with np.errstate(invalid='ignore'):
        adj_break = (~valid[:-1]) | (~valid[1:]) | (np.abs(depth_s[1:] - depth_s[:-1]) > step_tol)

    fy = float(k_arr[1, 1])
    rail_mask = np.zeros((hs, ws), dtype=np.uint8)
    candidate_cols = np.flatnonzero(np.any(in_band, axis=0))

    for col in candidate_cols:
        col_valid = valid[:, col]
        col_band = in_band[:, col]
        breaks = np.flatnonzero(adj_break[:, col])
        # Contiguous smooth-depth vertical segments [seg_start, seg_end] inclusive.
        starts = np.concatenate(([0], breaks + 1))
        ends = np.concatenate((breaks, [hs - 1]))
        for r0, r1 in zip(starts, ends):
            r0 = int(r0)
            r1 = int(r1)
            if not col_valid[r0]:
                continue
            if not col_band[r0:r1 + 1].any():
                continue
            # Must stay strictly inside image frame so clipped walls never mimic void.
            if r0 <= 0 or r1 >= hs - 1:
                continue
            seg_d = depth_s[r0:r1 + 1, col]
            seg_z = z_world[r0:r1 + 1, col]
            d_med = float(np.median(seg_d))
            z_med = float(np.median(seg_z))
            if not (min_height_m <= z_med <= max_height_m):
                continue
            px_height_m = d_med * stride / fy
            vert_span_m = float(np.max(seg_z) - np.min(seg_z)) + px_height_m
            if vert_span_m > float(max_thickness_m):
                continue

            # Require depth void (farther wall or open background) immediately
            # ABOVE r0 AND immediately BELOW r1.
            probe_rows = max(2, min(8, int(round(0.10 / max(px_height_m, 1e-4)))))
            d_top = float(depth_s[r0, col])
            d_bot = float(depth_s[r1, col])
            z_top = float(z_world[r0, col])
            standoff_top = max(0.035, 0.012 * d_top)
            standoff_bot = max(0.035, 0.012 * d_bot)

            above_slice = slice(max(0, r0 - probe_rows), r0)
            above = depth_s[above_slice, col]
            above_z = z_world[above_slice, col]
            below = depth_s[r1 + 1:min(hs, r1 + 1 + probe_rows), col]
            if above.size == 0 or below.size == 0:
                continue

            # Reject front lips of horizontal tabletops/shelves: pixels immediately
            # above r0 recede smoothly backward at the SAME elevation (|Z - z_top| <= 0.045 m)
            # across > max_thickness_m (high internal depth spread np.ptp(slab_depths)),
            # unlike a vertical wall behind a handrail where depth stays nearly constant
            # across rows at the same Z.
            horiz_slab = (
                np.isfinite(above)
                & np.isfinite(above_z)
                & (above > d_top)
                & (above <= d_top + 1.20)
                & (np.abs(above_z - z_top) <= 0.045)
            )
            if int(np.count_nonzero(horiz_slab)) >= 2:
                slab_depths = above[horiz_slab]
                if (
                    float(np.min(slab_depths) - d_top) <= 0.25
                    and float(np.ptp(slab_depths)) >= float(max_thickness_m)
                ):
                    continue

            # Require FINITE farther background depth above AND below the rail.
            # Never count stereo NaN dropouts on textureless flat walls as voids.
            above_void = np.isfinite(above) & (above > d_top + standoff_top)
            below_void = np.isfinite(below) & (below > d_bot + standoff_bot)
            if not (bool(above_void.any()) and bool(below_void.any())):
                continue
            rail_mask[r0:r1 + 1, col] = 1

    if int(np.count_nonzero(rail_mask)) < 10:
        return []

    # Small closing repairs single-pixel stereo holes without merging separate structures.
    closed = cv2.morphologyEx(rail_mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    closed = closed & valid.astype(np.uint8)
    count, labels = cv2.connectedComponents(closed, connectivity=8)

    raw_clusters: list[dict[str, Any]] = []
    for cid in range(1, count):
        comp = (labels == cid) & (rail_mask > 0)
        if int(np.count_nonzero(comp)) < 8:
            continue
        cloud = pts_s[comp]
        depths = depth_s[comp]
        finite_c = np.isfinite(cloud).all(axis=1)
        cloud = cloud[finite_c]
        depths = depths[finite_c]
        if len(cloud) < 8:
            continue
        mean = np.mean(cloud, axis=0)
        _, _, vt = np.linalg.svd(cloud - mean, full_matrices=False)
        raw_clusters.append({'cloud': cloud, 'depths': depths, 'mean': mean, 'axis': vt[0]})

    merged_clusters = _merge_colinear_rail_clusters(raw_clusters)

    handrails: list[dict[str, Any]] = []
    for cluster in merged_clusters:
        cloud = cluster['cloud']
        depths = cluster['depths']
        if len(cloud) < 12:
            continue
        mean = np.mean(cloud, axis=0)
        centered = cloud - mean
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        axis = vt[0]
        proj0 = centered @ axis
        proj1 = centered @ vt[1]
        proj2 = centered @ vt[2]

        length_m = float(np.percentile(proj0, 98) - np.percentile(proj0, 2))
        if length_m < float(min_span_m):
            continue
        pitch_deg = math.degrees(math.asin(min(1.0, abs(float(axis[2])))))
        if pitch_deg > 22.0:
            continue

        # 3D tube-slenderness check: rejects wide tabletops (> 0.14 m lateral width),
        # shelves, cabinets, and solid walls while preserving horizontal & ramp handrails.
        perp_span_1 = float(np.percentile(proj1, 95) - np.percentile(proj1, 5))
        perp_span_2 = float(np.percentile(proj2, 95) - np.percentile(proj2, 5))
        thickness_m = max(perp_span_1, perp_span_2)
        if thickness_m > float(max_thickness_m):
            continue

        height_m = float(np.median(cloud[:, 2]))
        if not (min_height_m <= height_m <= max_height_m):
            continue

        # Continuity check along rail length (rejects two isolated tiny brackets).
        t_lo, t_hi = float(np.percentile(proj0, 2)), float(np.percentile(proj0, 98))
        hist, _ = np.histogram(proj0, bins=4, range=(t_lo, t_hi))
        if int(np.count_nonzero(hist >= 2)) < 3:
            continue

        bbox = _project_world_points_to_bbox(cloud, k_arr, tf_arr, w, h)
        if bbox is None:
            continue

        # Side in camera optical frame (+x right, -x left).
        cam_center = (inv_tf[:3, :3] @ np.median(cloud, axis=0) + inv_tf[:3, 3])
        if cam_center[0] < -0.15:
            side = 'left'
        elif cam_center[0] > 0.15:
            side = 'right'
        else:
            side = 'center'

        slenderness = 1.0 - min(1.0, thickness_m / max(float(max_thickness_m), 1e-3))
        score = float(np.clip(0.60 + 0.25 * min(1.0, length_m / 1.5) + 0.15 * slenderness, 0.0, 0.99))
        handrails.append({
            'label': 'corrimão',
            'class_name': 'handrail',
            'height_m': round(height_m, 3),
            'length_m': round(length_m, 3),
            'thickness_m': round(thickness_m, 3),
            'pitch_deg': round(pitch_deg, 2),
            'side': side,
            'bbox': bbox,
            'depth_m': round(float(np.median(depths)), 3),
            'position': [round(float(v), 4) for v in np.median(cloud, axis=0)],
            'score': round(score, 4),
            'source': 'rgbd_geometric_fusion',
            'authorizes_motion': False,
        })

    handrails.sort(key=lambda item: (item['length_m'], item['score']), reverse=True)
    return handrails[:8]


def _box_iou_and_overlap(a: Sequence[float] | None, b: Sequence[float] | None) -> tuple[float, float, float]:
    if not a or not b or len(a) != 4 or len(b) != 4:
        return 0.0, 0.0, 0.0
    try:
        ax0, ay0, ax1, ay1 = map(float, a)
        bx0, by0, bx1, by1 = map(float, b)
    except (TypeError, ValueError):
        return 0.0, 0.0, 0.0
    ix = max(0.0, min(ax1, bx1) - max(ax0, bx0))
    iy = max(0.0, min(ay1, by1) - max(ay0, by0))
    inter = ix * iy
    area_a = max(0.0, (ax1 - ax0) * (ay1 - ay0))
    area_b = max(0.0, (bx1 - bx0) * (by1 - by0))
    union = area_a + area_b - inter
    iou = inter / union if union > 1e-9 else 0.0
    min_overlap = inter / min(area_a, area_b) if min(area_a, area_b) > 1e-9 else 0.0
    horiz_overlap = ix / max(1e-9, min(ax1 - ax0, bx1 - bx0))
    return iou, min_overlap, horiz_overlap


def _is_person_detection(det: dict[str, Any]) -> bool:
    cls_norm = _normalize_class_name(det.get('class_name', ''))
    lbl_norm = _normalize_class_name(det.get('label', ''))
    if cls_norm in _PERSON_CLASSES or lbl_norm in _PERSON_CLASSES:
        return True
    try:
        from nara_object_grounding import is_dynamic_label
        return is_dynamic_label(det.get('label', '')) or is_dynamic_label(det.get('class_name', ''))
    except ImportError:
        return False


def _is_glass_door_detection(det: dict[str, Any]) -> bool:
    cls_norm = _normalize_class_name(det.get('class_name', ''))
    lbl_low = ' '.join(str(det.get('label', '')).strip().lower().split())
    return cls_norm in _GLASS_DOOR_CLASSES or lbl_low in _GLASS_DOOR_CLASSES


def _estimate_detection_position_3d(
    det: dict[str, Any],
    depth: np.ndarray | None,
    k: np.ndarray | None,
    transform: np.ndarray | None,
    depth_m: float | None,
) -> tuple[float, float, float] | None:
    pos = det.get('position')
    if isinstance(pos, (list, tuple, np.ndarray)) and len(pos) >= 3:
        try:
            vals = (float(pos[0]), float(pos[1]), float(pos[2]))
            if all(math.isfinite(v) for v in vals):
                return vals
        except (TypeError, ValueError):
            pass
    if all(isinstance(det.get(key), (int, float)) for key in ('x', 'y')):
        x_val, y_val = float(det['x']), float(det['y'])
        z_val = float(det.get('z', 0.9))
        if all(math.isfinite(v) for v in (x_val, y_val, z_val)):
            return (x_val, y_val, z_val)
    bbox = det.get('bbox')
    if (
        depth_m is not None
        and math.isfinite(depth_m)
        and depth is not None
        and _valid_calibration(depth, k, transform)
        and bbox is not None
        and len(bbox) == 4
    ):
        h, w = depth.shape
        u_c = 0.5 * (float(bbox[0]) + float(bbox[2])) * w
        v_c = 0.5 * (float(bbox[1]) + float(bbox[3])) * h
        pt = project_pixels(np.array([u_c]), np.array([v_c]), np.array([depth_m]), np.asarray(k, float), np.asarray(transform, float))[0]
        if np.isfinite(pt).all():
            return (float(pt[0]), float(pt[1]), float(pt[2]))
    return None


def fuse_perception_hypotheses(
    visual_detections: Sequence[dict[str, Any]],
    doors: Sequence[dict[str, Any]],
    *,
    depth: np.ndarray | None = None,
    k: np.ndarray | None = None,
    transform: np.ndarray | None = None,
    min_wheelchair_door_width_m: float = MIN_WHEELCHAIR_DOOR_WIDTH_M,
    doorway_proximity_m: float = 1.20,
) -> dict[str, Any]:
    """Fuse open-vocab/YOLO detections, metric doorways, and RGB-D geometry.

    Flags narrow doors (``width_m < 0.80 m`` -> ``wheelchair_passable=False``,
    ``narrow_door=True``), glass doors, person-near-doorway proximity
    (``human_blocking_doorway=True``), and accessibility ramps/handrails.
    Strictly enforces ``authorizes_motion=False`` on every emitted hypothesis.
    """
    fused_objects: list[dict[str, Any]] = []
    person_entries: list[tuple[dict[str, Any], tuple[float, float, float] | None, float | None]] = []
    glass_entries: list[dict[str, Any]] = []
    visual_ramp_boxes: list[Sequence[float]] = []
    visual_handrail_boxes: list[Sequence[float]] = []

    for raw in visual_detections or ():
        if not isinstance(raw, dict):
            continue
        item = {**raw, 'authorizes_motion': False}
        bbox = item.get('bbox')
        depth_stats = None
        if depth is not None and bbox is not None and len(bbox) == 4:
            det_mask = item.get('mask')
            if det_mask is None:
                det_mask = item.get('mask_polygon')
            depth_stats = mask_depth_statistics(depth, bbox, det_mask)
            item['depth_stats'] = depth_stats
            if depth_stats['selected_depth_m'] is not None:
                item['depth_m'] = depth_stats['selected_depth_m']

        det_depth = item.get('depth_m')
        det_depth_f = float(det_depth) if isinstance(det_depth, (int, float)) and math.isfinite(det_depth) else None

        if _is_person_detection(item):
            item['dynamic'] = True
            item['persistent'] = False
            pos3d = _estimate_detection_position_3d(item, depth, k, transform, det_depth_f)
            if pos3d is not None and 'position' not in item:
                item['position'] = [round(v, 4) for v in pos3d]
            person_entries.append((item, pos3d, det_depth_f))

        if _is_glass_door_detection(item):
            item['glass_door'] = True
            glass_entries.append(item)

        cls_norm = _normalize_class_name(item.get('class_name') or item.get('label', ''))
        if cls_norm in _RAMP_CLASSES and bbox is not None:
            visual_ramp_boxes.append(bbox)
        if cls_norm in _HANDRAIL_CLASSES and bbox is not None:
            visual_handrail_boxes.append(bbox)

        fused_objects.append(item)

    hazards: list[dict[str, Any]] = []
    matched_glass_indices: set[int] = set()
    fused_doors: list[dict[str, Any]] = []

    for raw_door in doors or ():
        if not isinstance(raw_door, dict):
            continue
        door = {**raw_door, 'authorizes_motion': False}
        width_raw = door.get('width_m')
        width_m = float(width_raw) if isinstance(width_raw, (int, float)) and math.isfinite(width_raw) else None
        narrow_door = bool(width_m is not None and width_m < float(min_wheelchair_door_width_m))

        glass_door = bool(
            door.get('glass_door')
            or door.get('glass_hypothesis')
            or door.get('glass_detected')
            or door.get('state') == 'glass_hypothesis'
            or door.get('kind') == 'glass_sliding'
        )
        door_bbox = door.get('bbox')
        for g_idx, g_det in enumerate(glass_entries):
            iou, min_ov, _ = _box_iou_and_overlap(door_bbox, g_det.get('bbox'))
            if iou >= 0.15 or min_ov >= 0.25:
                glass_door = True
                matched_glass_indices.add(g_idx)

        door_xy = (
            (float(door['x']), float(door['y']))
            if all(isinstance(door.get(c), (int, float)) and math.isfinite(door[c]) for c in ('x', 'y'))
            else None
        )
        door_depth_raw = door.get('range_m', door.get('depth_m'))
        door_depth = (
            float(door_depth_raw)
            if isinstance(door_depth_raw, (int, float)) and math.isfinite(door_depth_raw)
            else None
        )
        if door_depth is None and door_xy is not None and transform is not None and np.asarray(transform).shape == (4, 4):
            tf_arr = np.asarray(transform, dtype=float)
            if np.isfinite(tf_arr).all():
                door_depth = float(math.hypot(door_xy[0] - tf_arr[0, 3], door_xy[1] - tf_arr[1, 3]))

        human_blocking = False
        closest_person_m: float | None = None
        prox_limit = max(float(doorway_proximity_m), (0.5 * width_m + 0.50) if width_m is not None else float(doorway_proximity_m))
        for p_det, p_pos3d, p_depth in person_entries:
            if door_xy is not None and p_pos3d is not None:
                dist = math.hypot(p_pos3d[0] - door_xy[0], p_pos3d[1] - door_xy[1])
                if dist <= prox_limit:
                    human_blocking = True
                    closest_person_m = dist if closest_person_m is None else min(closest_person_m, dist)
            else:
                iou, min_ov, h_ov = _box_iou_and_overlap(door_bbox, p_det.get('bbox'))
                if iou >= 0.10 or (min_ov >= 0.20 and h_ov >= 0.25):
                    if door_depth is not None and p_depth is not None:
                        depth_gap = abs(p_depth - door_depth)
                        if depth_gap <= float(doorway_proximity_m):
                            human_blocking = True
                            closest_person_m = depth_gap if closest_person_m is None else min(closest_person_m, depth_gap)
                    elif iou >= 0.15 or min_ov >= 0.30:
                        human_blocking = True

        blocked_surface = bool(
            door.get('blocking_surface_measured')
            or door.get('state') in {'closed_hypothesis', 'glass_hypothesis'}
            or door.get('opening_status') == 'closed_or_glass'
        )
        wheelchair_passable = bool(
            width_m is not None
            and not narrow_door
            and not glass_door
            and not human_blocking
            and not blocked_surface
        )

        door['narrow_door'] = narrow_door
        door['glass_door'] = glass_door
        if glass_door:
            door['glass_hypothesis'] = True
        door['human_blocking_doorway'] = human_blocking
        if closest_person_m is not None:
            door['person_distance_m'] = round(closest_person_m, 3)
        door['wheelchair_passable'] = wheelchair_passable
        door['authorizes_motion'] = False
        fused_doors.append(door)

        if narrow_door:
            hazards.append({
                'kind': 'narrow_door',
                'door_id': door.get('id'),
                'width_m': round(width_m, 3),
                'min_wheelchair_width_m': float(min_wheelchair_door_width_m),
                'bbox': door_bbox,
                'authorizes_motion': False,
            })
        if glass_door:
            hazards.append({
                'kind': 'glass_door',
                'door_id': door.get('id'),
                'bbox': door_bbox,
                'authorizes_motion': False,
            })
        if human_blocking:
            hazards.append({
                'kind': 'human_blocking_doorway',
                'door_id': door.get('id'),
                'person_distance_m': round(closest_person_m, 3) if closest_person_m is not None else None,
                'bbox': door_bbox,
                'authorizes_motion': False,
            })

    for g_idx, g_det in enumerate(glass_entries):
        if g_idx not in matched_glass_indices:
            hazards.append({
                'kind': 'glass_door',
                'door_id': None,
                'bbox': g_det.get('bbox'),
                'score': g_det.get('score', g_det.get('confidence')),
                'authorizes_motion': False,
            })

    ramps: list[dict[str, Any]] = []
    handrails: list[dict[str, Any]] = []
    if depth is not None and k is not None and transform is not None:
        ramp = detect_ramp_plane_rgbd(depth, k, transform)
        if ramp is not None:
            ramp['visual_corroborated'] = any(
                _box_iou_and_overlap(ramp.get('bbox'), rb)[0] >= 0.10 for rb in visual_ramp_boxes
            )
            ramp['authorizes_motion'] = False
            ramps.append(ramp)
            if not ramp['nbr9050_ok']:
                hazards.append({
                    'kind': 'steep_ramp',
                    'slope_pct': ramp['slope_pct'],
                    'slope_deg': ramp['slope_deg'],
                    'nbr9050_max_pct': NBR9050_MAX_SLOPE_PCT,
                    'bbox': ramp.get('bbox'),
                    'authorizes_motion': False,
                })

        for rail in detect_handrails_rgbd(depth, k, transform):
            rail['visual_corroborated'] = any(
                _box_iou_and_overlap(rail.get('bbox'), hb)[0] >= 0.10 for hb in visual_handrail_boxes
            )
            rail['authorizes_motion'] = False
            handrails.append(rail)

    return {
        'objects': fused_objects,
        'doors': fused_doors,
        'ramps': ramps,
        'handrails': handrails,
        'hazards': hazards,
        'authorizes_motion': False,
    }
