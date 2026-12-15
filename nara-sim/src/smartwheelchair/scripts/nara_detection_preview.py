"""Frame-bound camera annotations. No ROS publishers or motor authority."""
import os
import base64
import math
import copy
from pathlib import Path
import cv2
import numpy as np


def _resolve_preview_threshold(default=0.38):
    for key in ('NARA_PREVIEW_DETECTOR_THRESHOLD', 'NARA_DETECTOR_THRESHOLD'):
        raw = os.getenv(key, '').strip()
        if raw:
            try:
                val = float(raw)
                if 0.0 < val < 1.0:
                    return val
            except ValueError:
                pass
    return float(default)


class ObjectPreviewDetector:
    def __init__(self):
        self.model=None;self.error=None;self._yolox=None;self.backend='none'
        weights=os.getenv('NARA_OBJECT_YOLO_WEIGHTS','')
        self.weights_path=weights
        self.model_name=Path(weights).stem if weights.strip() else 'yolo11n'
        if weights:
            try:
                if not Path(weights).is_file():raise ValueError('Pesos de objetos não encontrados')
                from ultralytics import YOLO
                from nara_inference_budget import configure_detector
                self.model=configure_detector(YOLO(weights,task='detect'))
                self.backend='ultralytics_yolo'
            except (ImportError,OSError,RuntimeError,ValueError) as exc:self.error=str(exc)
            return
        preview_backend = os.getenv('NARA_PREVIEW_OBJECT_BACKEND', 'yolox').strip().lower()
        if preview_backend in {'none', 'off', '0', 'false', 'disabled'}:
            return
        try:
            from nara_object_detector import YoloXDetector
            yolox_path = Path(
                os.getenv('NARA_DETECTOR_MODEL', '').strip()
                or str(Path(__file__).resolve().parents[3] / 'models/yolox_s.onnx')
            )
            if yolox_path.is_file():
                det = YoloXDetector(path=yolox_path, threshold=_resolve_preview_threshold())
                self._yolox = det
                self.model = det
                self.weights_path = str(yolox_path)
                self.model_name = 'yolox_s_coco'
                self.backend = 'opencv_dnn_yolox'
        except Exception as exc:
            self.error = str(exc)[:160]

    def detect(self,rgb):
        if self.model is None:return []
        from nara_object_detector import is_indoor_assistive_label
        if self._yolox is not None:
            raw = self._yolox.detect(rgb)
            status = getattr(self._yolox, 'status', {})
            self.error = status.get('error') if status.get('state') == 'unavailable' else None
            return [
                {
                    'label': str(item['label']),
                    'confidence': round(float(item.get('score', 0.0)), 3),
                    'bbox': list(item['bbox']),
                    'source': 'yolox_object',
                    'model': self.model_name,
                    'status': 'visual_hypothesis',
                }
                for item in raw
                if is_indoor_assistive_label(item.get('label'), item.get('class_name'))
                and not is_wheelchair_ego_body_bbox(item.get('bbox'))
            ]
        h,w=rgb.shape[:2];objects=[]
        for result in self.model.predict(cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),conf=.65,imgsz=480,max_det=12,verbose=False):
            for box in result.boxes:
                l,t,r,b=box.xyxy[0].cpu().tolist()
                lbl = str(self.model.names[int(box.cls.item())])
                bbox = [l/w,t/h,r/w,b/h]
                if not is_indoor_assistive_label(lbl) or is_wheelchair_ego_body_bbox(bbox):
                    continue
                objects.append({'label':lbl,'confidence':round(float(box.conf.item()),3),
                                'bbox':bbox,'source':'yolo_object','model':self.model_name,
                                'status':'visual_hypothesis'})
        self.error=None
        return objects


def is_wheelchair_ego_body_bbox(bbox, depth=None) -> bool:
    """Reject boxes inside the lower-foreground wheelchair footrest/lap/armrest ego zone.

    Pure sensor/camera-frame geometry (no world coordinates or room names):
    - Entire box in the bottom 22% strip (``top >= 0.78``); OR
    - Bottom-edge pinned strip (``bottom >= 0.93`` and vertical center ``>= 0.78``),
      which catches near-clipped/NaN footrest detections like [0.42, 0.93, 0.58, 1.0]; OR
    - Lower-30% box (``bottom >= 0.70`` and center ``>= 0.70``) whose calibrated
      median depth is ``< 0.92 m`` (wheelchair chassis / lap right before the mast).
    """
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return False
    try:
        l, t, r, b = (float(v) for v in bbox)
    except (TypeError, ValueError):
        return False
    if not all(math.isfinite(v) for v in (l, t, r, b)):
        return False
    l, t = max(0., min(1., l)), max(0., min(1., t))
    r, b = max(0., min(1., r)), max(0., min(1., b))
    if not (l < r and t < b):
        return False
    cy = 0.5 * (t + b)
    if t >= 0.78:
        return True
    if b >= 0.93 and cy >= 0.78:
        return True
    if depth is not None and b >= 0.70 and cy >= 0.70:
        try:
            h, w = depth.shape[:2]
            if h > 0 and w > 0:
                x0 = max(0, int(l * w))
                x1 = min(w, int(r * w))
                y0 = max(0, int(t * h))
                y1 = min(h, int(b * h))
                if x1 > x0 and y1 > y0:
                    step = max(1, math.ceil(max(x1 - x0, y1 - y0) / 24))
                    patch = depth[y0:y1:step, x0:x1:step]
                    valid = np.isfinite(patch) & (patch >= 0.05) & (patch <= 8.0)
                    if int(np.count_nonzero(valid)) >= 6:
                        if float(np.median(patch[valid])) < 0.92:
                            return True
        except Exception:
            pass
    return False


def filter_doorframe_false_objects(objects, doors=(), door_candidates=(), *, depth=None):
    """Filter impossible outdoor COCO classes, ego-body footrests, and doorpost fridge FPs.

    Purely image/door-geometry + indoor assistive ontology consistency: never
    uses room names or simulator IDs, and preserves genuine furniture & people.
    """
    if not objects:
        return []
    door_boxes = []
    for door in (*doors, *door_candidates):
        box = door.get('bbox') if isinstance(door, dict) else None
        if isinstance(box, (list, tuple)) and len(box) == 4:
            try:
                vals = [float(v) for v in box]
                if all(math.isfinite(v) for v in vals) and vals[2] > vals[0] and vals[3] > vals[1]:
                    door_boxes.append(vals)
            except (TypeError, ValueError):
                pass
    from nara_object_detector import is_indoor_assistive_label
    from nara_object_grounding import box_coverage, category_key
    filtered = []
    for obj in objects:
        if not isinstance(obj, dict):
            continue
        bbox = obj.get('bbox')
        if is_wheelchair_ego_body_bbox(bbox, depth=depth):
            continue
        if obj.get('dynamic') is True:
            filtered.append(obj)
            continue
        if not is_indoor_assistive_label(obj.get('label'), obj.get('class_name')):
            continue
        key = category_key(obj.get('label', ''))
        conf = float(obj.get('confidence', obj.get('score', 0.0)) or 0.0)
        if (door_boxes and key == 'geladeira' and conf < 0.65
                and isinstance(bbox, (list, tuple)) and len(bbox) == 4
                and any(box_coverage(bbox, db) >= 0.50 or box_coverage(db, bbox) >= 0.50 for db in door_boxes)):
            continue
        filtered.append(obj)
    return filtered


def _resolve_detector_model(detections=(), model_name=None):
    """Derive object detector provenance from explicit metadata or configured weights."""
    if model_name is not None and str(model_name).strip():
        return str(model_name).strip()
    for item in detections:
        tag = item.get('model') or item.get('detector_model')
        if tag and str(tag).strip():
            return str(tag).strip()
    weights = os.getenv('NARA_OBJECT_YOLO_WEIGHTS', '').strip()
    if weights:
        return Path(weights).stem
    return 'yolo11n'


def record_detector_view(memory,target_map,packet,capture,detections,jpeg,*,anchor_poses=None,model_name=None,portals=None,extra_labels=()):
    """Persist distinct capture views without waiting for a VLM.

    Seeing no COCO classes never proves a place is empty. View identity is bound
    to the historical doorway visit, and repeated stationary frames are skipped.
    """
    if not jpeg:return None
    resolved_model=_resolve_detector_model(detections,model_name)
    with memory.lock:
        memory.reserve(capture)
        for frame in memory.keyframes[-100:]:
            pose=frame['pose']
            if frame.get('visit_id')!=capture['visit_id']:continue
            angle=abs(math.atan2(math.sin(pose['yaw']-capture['yaw']),math.cos(pose['yaw']-capture['yaw'])))
            if math.hypot(pose['x']-capture['x'],pose['y']-capture['y'])<.6 and angle<math.radians(30):return None
        _,depth,k,transform,stamp,_=packet
        from nara_object_detector import is_indoor_assistive_label
        proposals=[
            {'label':d['label'],'bbox':d['bbox'],'score':d['confidence'],'source':'detector'}
            for d in detections
            if is_indoor_assistive_label(d.get('label'), d.get('class_name'))
            and not is_wheelchair_ego_body_bbox(d.get('bbox'), depth=depth)
            and proposal_has_valid_object_elevation(d['bbox'],depth,k,transform)
        ]
        active_portals = portals if portals is not None else list(getattr(memory, 'portals', ()))
        objects=target_map.add_proposals(
            proposals,depth,k,transform,resolved_model,capture['frame_id'],stamp,
            capture=capture,rgb=packet[0],anchor_poses=anchor_poses,portals=active_portals,
        )
        labels=list(dict.fromkeys([p['label'] for p in proposals] + [str(l).strip() for l in extra_labels if str(l).strip()]))
        scene={'room_type':'desconhecido','description':
               (f'Hipóteses do detector ({resolved_model}) nesta vista: '+', '.join(labels)+'.') if labels else
               f'Nenhuma classe reconhecida pelo detector ({resolved_model}) nesta vista; isso não significa ausência de objetos.',
               'visible_labels':labels,'proposals':proposals,'analysis_status':'detector_only',
               'detector_model':resolved_model,
               'detector_evidence':[{'label':p['label'],'score':p['score'],'source':resolved_model} for p in proposals]}
        frame=memory.add(capture,scene,objects,base64.b64encode(jpeg).decode(),resolved_model,stamp)
        partition = getattr(memory, 'partition', None)
        partition_meta = getattr(memory, 'partition_meta', None)
        partition_ids = getattr(memory, 'partition_ids', {})
        can_associate_partition = (
            partition is not None
            and isinstance(partition_meta, dict)
            and partition_meta.get('frame_id') == capture.get('frame_id')
        )
        if can_associate_partition:
            from nara_place_geometry import object_place_label
        with target_map.lock:
            for obj in target_map.objects:
                if obj['id'] not in frame['object_ids']:continue
                if capture.get('slam_anchor') and not obj.get('slam_anchor'):
                    obj['slam_anchor']=copy.deepcopy(capture['slam_anchor'])
                    obj['anchor_position']={k:obj[k] for k in ('x','y')}
                obj.setdefault('detector_evidence_views',[]).append(frame['id'])
                obj['detector_evidence_views']=list(dict.fromkeys(obj['detector_evidence_views']))[-20:]
                obj['evidence_keyframe_id']=frame['id']
                if len(obj['detector_evidence_views'])>=2 and obj.get('semantic_status') in {'detector_proposal','vlm_proposal'}:
                    obj['semantic_status']='multi_view_supported'
                # Capturing from a room does not locate every visible object in
                # that room: a doorway can expose a neighbouring room.
                if can_associate_partition:
                    lbl = object_place_label(partition, partition_meta, (obj['x'], obj['y']), frame.get('pose'))
                    reg = partition_ids.get(lbl)
                    if reg:
                        obj['region_id'] = reg
                        obj['place_association'] = 'nearby_observed_floor'
                    else:
                        obj.setdefault('place_association', 'unknown')
                else:
                    obj.setdefault('place_association','unknown')
        return frame


OPENING_STATUS_VALUES = frozenset({
    'open_confirmed',
    'verifying',
    'closed_or_glass',
    'needs_approach',
})


def _door_viewing_geometry(door, packet):
    """Compute real camera-to-doorway viewing range, incidence angle, and frontal readiness."""
    if packet is None or not isinstance(door, dict):
        return None
    try:
        px = float(door['x'])
        py = float(door['y'])
        pyaw = float(door['yaw'])
        tf = np.asarray(packet[3], dtype=float)
        if tf.shape != (4, 4) or not np.isfinite([px, py, pyaw, *tf.ravel()]).all():
            return None
    except (KeyError, TypeError, ValueError, IndexError):
        return None
    centre = np.array([px, py], dtype=float)
    normal = np.array([math.cos(pyaw), math.sin(pyaw)], dtype=float)
    tangent = np.array([-normal[1], normal[0]], dtype=float)
    vec = centre - tf[:2, 3]
    camera_range_m = float(math.hypot(vec[0], vec[1]))
    side = float(vec @ normal)
    standoff_m = abs(side)
    lateral = abs(float(vec @ tangent))
    incidence_deg = float(math.degrees(math.atan2(lateral, max(standoff_m, 1e-6))))
    through = (math.copysign(1.0, side) if abs(side) > 1e-6 else 1.0) * normal
    facing = float(tf[:2, 2] @ through) > 0.15
    rgb = packet[0]
    img_w = int(rgb.shape[1]) if rgb is not None and hasattr(rgb, 'shape') and len(rgb.shape) >= 2 else 640
    bbox = door.get('bbox')
    projected_width_px = None
    if isinstance(bbox, (list, tuple)) and len(bbox) == 4 and all(isinstance(v, (int, float)) for v in bbox):
        projected_width_px = float((bbox[2] - bbox[0]) * img_w)
    min_px = min(64.0, 0.25 * img_w)
    max_inc = 48.0 if camera_range_m <= 1.95 else 35.0
    frontal_ready = (
        facing
        and 0.55 <= standoff_m <= 2.65
        and camera_range_m <= 2.85
        and incidence_deg <= max_inc
        and (projected_width_px is None or projected_width_px >= min_px)
    )
    return {
        'camera_range_m': round(camera_range_m, 3),
        'standoff_m': round(standoff_m, 3),
        'incidence_deg': round(incidence_deg, 2),
        'projected_width_px': round(projected_width_px, 1) if projected_width_px is not None else None,
        'frontal_ready': bool(frontal_ready),
    }


def classify_door_opening_status(
    door,
    *,
    packet=None,
    now=None,
    opening_evidence=None,
    inspecting_ids=(),
    closed_door_ids=(),
    max_evidence_age_s=20.0,
):
    """Classify real-sensor opening_status for HMI display without ever guessing open.

    Returns one of: 'open_confirmed', 'verifying', 'closed_or_glass', 'needs_approach'.
    """
    door_id = door.get('id') if isinstance(door, dict) else None
    ev = opening_evidence if isinstance(opening_evidence, dict) else None

    # 1. Fail-closed first: any blocking surface, closed leaf, or glass hypothesis.
    if (
        door.get('blocking_surface_measured') is True
        or _is_closed_leaf_entry(door)
        or door.get('state') in {'closed_hypothesis', 'glass_hypothesis', 'unknown_hypothesis'}
        or door.get('glass_hypothesis') is True
        or door.get('closed_hypothesis') is True
        or (door_id and door_id in closed_door_ids)
        or (
            ev is not None
            and (
                ev.get('status') == 'closed_or_glass'
                or ev.get('hypothesis') in {'closed_hypothesis', 'glass_hypothesis'}
                or ev.get('blocking_surface_measured') is True
                or ev.get('glass_hypothesis') is True
                or ev.get('closed_hypothesis') is True
            )
        )
    ):
        return 'closed_or_glass'

    # 2. Real-sensor verified frontal open confirmation (RGB-D + VLM, strictly fresh).
    if (
        ev is not None
        and ev.get('source') == 'frontal_rgbd_vlm'
        and ev.get('leaf_state') == 'open'
        and ev.get('status') == 'open_confirmed'
        and ev.get('blocking_surface_measured') is False
        and ('width_m' in door or ev.get('portal_confirmed') is True)
    ):
        recorded = ev.get('recorded_monotonic')
        fresh = True
        if now is not None and recorded is not None:
            age = float(now) - float(recorded)
            fresh = math.isfinite(age) and 0.0 <= age <= float(max_evidence_age_s)
        geom = _door_viewing_geometry(door, packet) if packet is not None else None
        if fresh and (geom is None or geom['frontal_ready']):
            return 'open_confirmed'

    # 3. Active focused inspection currently queued or running for this doorway.
    if door_id and door_id in inspecting_ids:
        return 'verifying'

    # 4. Unconfirmed provisional jamb or oblique/far viewing geometry needs closer frontal approach.
    if 'width_m' not in door:
        return 'needs_approach'
    if ev is not None and ev.get('status') == 'needs_approach':
        return 'needs_approach'
    geom = _door_viewing_geometry(door, packet)
    if geom is None or not geom['frontal_ready']:
        return 'needs_approach'
    return 'verifying'


def _place_label_rect(x, y_baseline, tw, th, placed, frame_w, frame_h, *, footer_h=28):
    """Find a non-overlapping banner rectangle by staggering vertically if needed."""
    bw = tw + 6
    bh = th + 9
    x0 = max(0, min(int(x), max(0, frame_w - bw)))
    y0_ideal = max(2, min(int(y_baseline) - th - 6, max(2, frame_h - footer_h - bh)))
    max_y0 = max(2, frame_h - footer_h - bh)
    step = bh + 3

    def _overlap_area(ax0, ay0, ax1, ay1):
        total = 0
        for bx0, by0, bx1, by1 in placed:
            ix = min(ax1, bx1) - max(ax0, bx0)
            iy = min(ay1, by1) - max(ay0, by0)
            if ix > 0 and iy > 0:
                total += ix * iy
        return total

    offsets = [0]
    for k in range(1, 10):
        offsets.append(k * step)
        offsets.append(-k * step)

    best_y0 = y0_ideal
    best_ov = None
    for dy in offsets:
        cand_y0 = max(2, min(max_y0, y0_ideal + dy))
        ov = _overlap_area(x0, cand_y0, x0 + bw, cand_y0 + bh)
        if ov == 0:
            best_y0 = cand_y0
            break
        if best_ov is None or ov < best_ov:
            best_ov = ov
            best_y0 = cand_y0

    placed.append((x0, best_y0, x0 + bw, best_y0 + bh))
    return x0, best_y0, best_y0 + th + 6


def annotate(rgb,doors,objects,stamp,door_candidates=(),*,ramps=(),handrails=()):
    """Encode the exact image sent to detection, never a later live frame."""
    frame=cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR);h,w=frame.shape[:2]
    status_tags = {
        'open_confirmed': ('abertura confirmada', (80, 220, 130)),
        'verifying': ('verificando abertura', (60, 200, 240)),
        'closed_or_glass': ('fechada ou vidro', (90, 110, 245)),
        'needs_approach': ('aproximar para confirmar', (240, 200, 60)),
    }
    placed_labels = []
    for detection in [*objects,*ramps,*handrails,*door_candidates,*doors]:
        box=detection.get('bbox')
        if not box or len(box)!=4 or not np.isfinite(box).all():continue
        l,t,r,b=np.clip(box,0,1);p=(int(l*w),int(t*h));q=(int(r*w),int(b*h))
        outline=detection.get('frame_outline')
        opening_status = detection.get('opening_status')
        if outline and len(outline)==4 and np.isfinite(outline).all():
            points=(np.clip(np.asarray(outline),0,1)*[w,h]).astype(np.int32)
            outline_color = status_tags[opening_status][1] if opening_status in status_tags else (240,200,60)
            # Three observed sides: never draw a fictitious threshold on the floor.
            cv2.polylines(frame,[points],False,outline_color,2)
        mask_poly = detection.get('mask_polygon')
        if isinstance(mask_poly, (list, tuple)) and len(mask_poly) >= 3:
            poly_arr = np.asarray(mask_poly, dtype=float)
            if poly_arr.ndim == 2 and poly_arr.shape[1] == 2 and np.isfinite(poly_arr).all():
                poly_pts = (np.clip(poly_arr, 0, 1) * [w, h]).astype(np.int32)
                cv2.polylines(frame, [poly_pts], True, (80, 220, 200), 1, cv2.LINE_AA)
        is_ramp = (
            detection.get('source') == 'rgbd_geometric_fusion'
            and (detection.get('class_name') == 'ramp' or 'slope_pct' in detection)
        )
        is_handrail = (
            detection.get('source') == 'rgbd_geometric_fusion'
            and detection.get('class_name') == 'handrail'
        )
        if is_ramp:
            slope_pct = float(detection.get('slope_pct', 0.0))
            nbr_ok = detection.get('nbr9050_ok')
            nbr_tag = 'NBR 9050 OK' if nbr_ok else 'NBR 9050 >8.33%'
            label = f"Rampa {slope_pct:.1f}% | {nbr_tag}"
            color = (80, 220, 130) if nbr_ok else (70, 95, 245)
        elif is_handrail:
            h_val = detection.get('height_m')
            l_val = detection.get('length_m')
            if isinstance(h_val, (int, float)) and isinstance(l_val, (int, float)):
                label = f"Corrimao {h_val:.2f}m ({l_val:.1f}m)"
            else:
                label = 'Corrimao RGB-D'
            color = (220, 190, 60)
        elif 'width_m' in detection:
            width_m = float(detection['width_m'])
            is_narrow = bool(
                detection.get('narrow_door')
                or detection.get('narrow_for_wheelchair')
                or (detection.get('wheelchair_passable') is False and width_m < 0.80)
            )
            human_blocking = bool(detection.get('human_blocking_doorway'))
            is_glass = bool(detection.get('glass_door') or detection.get('glass_detected'))
            if opening_status in status_tags:
                tag_text, color = status_tags[opening_status]
                label = f"Batente | largura {width_m:.2f} m | {tag_text}"
            elif is_narrow:
                label = f"Batente | largura {width_m:.2f} m | estreita (<0.80 m)"
                color = (70, 95, 245)
            else:
                label = f"Batente | largura {width_m:.2f} m | abertura incerta"; color = (240, 200, 60)
            if is_narrow and 'estreita' not in label:
                label += ' | estreita (<0.80 m)'
                if opening_status != 'closed_or_glass':
                    color = (70, 95, 245)
            if is_glass and 'vidro' not in label:
                label += ' | vidro'
            if human_blocking:
                label += ' | pessoa no vao'
        elif detection.get('measurement_state')=='unconfirmed':
            source='YOLO' if detection.get('source')=='yolo_rgbd_frame' else 'visao'
            part='Folha da porta?' if detection.get('component')=='door_leaf' else 'Batente?'
            if opening_status in status_tags:
                tag_text, color = status_tags[opening_status]
                prefix = 'Batente' if detection.get('frame_geometry_status')=='jamb_depth_measured' else f"{part} {source}"
                label = f"{prefix} | {tag_text}"
            else:
                label=('Batente | abertura incerta' if detection.get('frame_geometry_status')=='jamb_depth_measured'
                       else f"{part} {source} | abertura nao confirmada");color=(40,185,240)
        elif detection.get('source') in {'rgbd_multiview','rgbd_single_view'}:
            label=f"{detection['label']}? RGB-D | {detection['views']} vistas";color=(40,185,240)
        else:
            model_tag=detection.get('model') or detection.get('detector_model') or 'detector'
            conf=float(detection.get('confidence',detection.get('score',0.0)) or 0.0)
            label=f"{detection['label']}? {model_tag} {conf:.0%}";color=(40,185,240)
        if "width_m" not in detection and detection.get("component")!="door_frame" or is_ramp or is_handrail:
            cv2.rectangle(frame,p,q,color,2)
        (tw,th),_=cv2.getTextSize(label,cv2.FONT_HERSHEY_SIMPLEX,.45,1)
        y_base=max(th+8,p[1]);x_pref=min(p[0],max(0,w-tw-8))
        lx,ly0,ly_text=_place_label_rect(x_pref,y_base,tw,th,placed_labels,w,h)
        cv2.rectangle(frame,(lx,ly0),(lx+tw+6,ly0+th+9),(15,42,32),-1)
        cv2.putText(frame,label,(lx+3,ly_text),cv2.FONT_HERSHEY_SIMPLEX,.45,color,1,cv2.LINE_AA)
    cv2.rectangle(frame,(0,h-25),(w,h),(15,42,32),-1)
    cv2.putText(frame,f"Captura {stamp:.2f}s | hipoteses visuais nao autorizam movimento",
                (8,h-8),cv2.FONT_HERSHEY_SIMPLEX,.42,(240,245,240),1,cv2.LINE_AA)
    ok,jpeg=cv2.imencode('.jpg',frame,[cv2.IMWRITE_JPEG_QUALITY,85])
    return jpeg.tobytes() if ok else None


def overlay_matches_pose(capture, current, age):
    """A stale asynchronous image must not paint old contours on a moving camera.

    Until tracked/reprojected, show overlays only within the registration budget.
    This is a presentation gate, never navigation or collision authority.
    """
    if capture is None or current is None or not 0<=age<1.5:return False
    if len(capture)!=3 or len(current)!=3 or not np.isfinite([*capture,*current]).all():return False
    angle=math.atan2(math.sin(current[2]-capture[2]),math.cos(current[2]-capture[2]))
    return math.hypot(current[0]-capture[0],current[1]-capture[1])<.08 and abs(angle)<.05


def _same_display_door(door, previous):
    if door.get('id') and door['id'] == previous.get('id'):
        return True
    if all(isinstance(item.get('yaw'), (int, float)) for item in (door, previous)):
        if abs(math.sin(door['yaw'] - previous['yaw'])) >= .35:
            return False
    return (all(key in item for item in (door, previous) for key in ('x', 'y'))
            and math.hypot(door['x'] - previous['x'], door['y'] - previous['y']) < .35)


def _same_projected_door_boxes(first, second):
    """True when two projected doorway/leaf boxes refer to the same physical aperture."""
    a, b = first.get('bbox'), second.get('bbox')
    if not a or not b or len(a) != 4 or len(b) != 4:
        return False
    try:
        ax0, ay0, ax1, ay1 = (float(v) for v in a)
        bx0, by0, bx1, by1 = (float(v) for v in b)
    except (TypeError, ValueError):
        return False
    if not all(math.isfinite(v) for v in (ax0, ay0, ax1, ay1, bx0, by0, bx1, by1)):
        return False
    inter = max(0., min(ax1, bx1) - max(ax0, bx0)) * max(0., min(ay1, by1) - max(ay0, by0))
    area_a = max(0., (ax1 - ax0) * (ay1 - ay0))
    area_b = max(0., (bx1 - bx0) * (by1 - by0))
    union = area_a + area_b - inter
    if union <= 0.:
        return False
    if inter >= .55 * union:
        return True
    min_area = min(area_a, area_b)
    max_area = max(area_a, area_b)
    return min_area > 0. and (inter / min_area) >= .78 and (min_area / max_area) >= .35


def _has_finite_xy(item):
    return all(
        isinstance(item.get(k), (int, float))
        and not isinstance(item.get(k), bool)
        and math.isfinite(item.get(k))
        for k in ('x', 'y')
    )


def _deduplicate_frame_leaf_pairs(entries, *, closed_by_id=None, pose=None):
    """Merge unique 1-to-1 overlapping (door_frame, door_leaf) pairs in HUD display.

    Prevents a single closed/glass doorway from double-counting as both a frame
    and a leaf ('2 portas · 2 fechadas'), while strictly preserving ambiguous
    multi-jamb overlaps and distant doorways seen through a foreground frame.
    """
    closed_map = closed_by_id if isinstance(closed_by_id, dict) else {}
    frame_indices = []
    leaf_indices = []
    for idx, (kind, item) in enumerate(entries):
        if kind == 'doors' or (_has_finite_xy(item) and not _is_closed_leaf_entry(item)):
            frame_indices.append(idx)
        elif not _has_finite_xy(item) and _is_closed_leaf_entry(item):
            leaf_indices.append(idx)
    if not frame_indices or not leaf_indices:
        return entries

    def _matches(frame_item, leaf_item):
        fid = frame_item.get('id')
        lid = leaf_item.get('id')
        if fid and leaf_item.get('observed_portal_id') == fid:
            return True
        rec = closed_map.get(lid) if lid else None
        if isinstance(rec, dict) and fid and rec.get('observed_portal_id') == fid:
            return True
        if _same_projected_door_boxes(frame_item, leaf_item):
            return True
        if (isinstance(rec, dict) and _has_finite_xy(frame_item)
                and isinstance(rec.get('position'), (list, tuple)) and len(rec['position']) >= 2
                and pose is not None and len(pose) >= 3):
            try:
                jx, jy = float(frame_item['x']), float(frame_item['y'])
                lx, ly = float(rec['position'][0]), float(rec['position'][1])
                px, py, pyaw = float(pose[0]), float(pose[1]), float(pose[2])
                if math.isfinite(jx + jy + lx + ly + px + py + pyaw) and math.hypot(jx - lx, jy - ly) <= .75:
                    jb = math.atan2(math.sin(math.atan2(jy - py, jx - px) - pyaw),
                                    math.cos(math.atan2(jy - py, jx - px) - pyaw))
                    lb = math.atan2(math.sin(math.atan2(ly - py, lx - px) - pyaw),
                                    math.cos(math.atan2(ly - py, lx - px) - pyaw))
                    if abs(math.degrees(jb - lb)) <= 12.0:
                        return True
            except (TypeError, ValueError):
                pass
        return False

    pairs = [
        (fi, li)
        for fi in frame_indices
        for li in leaf_indices
        if _matches(entries[fi][1], entries[li][1])
    ]
    if not pairs:
        return entries
    unique_pairs = [
        (fi, li) for fi, li in pairs
        if sum(f == fi for f, _ in pairs) == 1 and sum(l == li for _, l in pairs) == 1
    ]
    if not unique_pairs:
        return entries

    drop_indices = set()
    replacements = {}
    for fi, li in unique_pairs:
        f_kind, f_item = entries[fi]
        _, l_item = entries[li]
        lid = l_item.get('id')
        fid = f_item.get('id')
        leaf_is_glass = bool(
            l_item.get('glass_hypothesis') is True
            or l_item.get('glass_detected') is True
            or l_item.get('state') == 'glass_hypothesis'
            or (isinstance(closed_map.get(lid), dict) and closed_map[lid].get('kind') == 'glass_sliding')
        )
        if f_kind == 'doors':
            # Keep the measured portal as the single HUD entry, carrying leaf provenance
            # so current_door_observations() and handle/opening checks retain full linkage.
            updated = dict(f_item)
            if lid:
                updated['closed_leaf_id'] = lid
            if l_item.get('state') in {'closed_hypothesis', 'glass_hypothesis', 'unknown_hypothesis'}:
                updated['closed_leaf_state'] = l_item['state']
                updated['closed_hypothesis'] = True
            if leaf_is_glass:
                updated['glass_hypothesis'] = True
                updated['glass_detected'] = True
            replacements[fi] = (f_kind, updated)
            drop_indices.add(li)
        elif lid and (lid in closed_map or l_item.get('current_depth_verified') is True):
            # Unmeasured frame candidate paired 1-to-1 with an active closed-door leaf:
            # keep the closed leaf ID for dialogue/handle missions, attaching calibrated
            # frame geometry without exposing uncalibrated glass depth as top-level x/y.
            updated = dict(l_item)
            if fid:
                updated['paired_frame_id'] = fid
                if str(fid).startswith('portal-') and not updated.get('observed_portal_id'):
                    updated['observed_portal_id'] = fid
            updated['paired_frame_geometry'] = {
                k: f_item[k] for k in ('id', 'x', 'y', 'yaw', 'frame_id', 'frame_geometry_status', 'width_m')
                if k in f_item
            }
            if 'frame_outline' not in updated and f_item.get('frame_outline') is not None:
                updated['frame_outline'] = f_item['frame_outline']
            if 'frame_outline_3d' not in updated and f_item.get('frame_outline_3d') is not None:
                updated['frame_outline_3d'] = f_item['frame_outline_3d']
            if leaf_is_glass:
                updated['glass_hypothesis'] = True
                updated['glass_detected'] = True
            replacements[li] = ('door_candidates', updated)
            drop_indices.add(fi)
        else:
            # Synthetic or unmatched preview-only leaf without closed_doors store: keep frame.
            updated = dict(f_item)
            if lid:
                updated['closed_leaf_id'] = lid
            updated['closed_hypothesis'] = True
            if leaf_is_glass:
                updated['glass_hypothesis'] = True
                updated['glass_detected'] = True
            replacements[fi] = (f_kind, updated)
            drop_indices.add(li)

    result = []
    for idx, entry in enumerate(entries):
        if idx in drop_indices:
            continue
        result.append(replacements.get(idx, entry))
    return result


def _rebased_frame_outline(door, poses=None, *, inner_uprights=False):
    """Return current map-frame 4x3 jamb/leaf outline, rebasing across SLAM loop closures."""
    from nara_place_geometry import portal_frame_outline

    anchor = door.get('slam_anchor')
    if (poses and anchor and anchor.get('id') in poses
            and isinstance(door.get('anchor_pose'), dict)):
        old = anchor['pose']
        new = poses[anchor['id']]
        ap = door['anchor_pose']
        if all(isinstance(d.get(k), (int, float)) for d in (old, new, ap) for k in ('x', 'y', 'yaw')):
            angle = new['yaw'] - old['yaw']
            c, s = math.cos(angle), math.sin(angle)
            dx, dy = ap['x'] - old['x'], ap['y'] - old['y']
            rebased = {
                **door,
                'x': new['x'] + c * dx - s * dy,
                'y': new['y'] + s * dx + c * dy,
                'yaw': math.atan2(math.sin(ap['yaw'] + angle), math.cos(ap['yaw'] + angle)),
            }
            return portal_frame_outline(rebased, inner_uprights=inner_uprights)
    return portal_frame_outline(door, inner_uprights=inner_uprights)


def _is_closed_leaf_entry(door):
    return (door.get('component') == 'door_leaf'
            or door.get('state') in {'closed_hypothesis', 'glass_hypothesis'}
            or door.get('source') == 'current_rgbd_closed_door_projection')


def _interior_surface_supported(camera, depth, k):
    """Require current interior depth agreement for projected closed-leaf quads.

    Prevents an opened doorway from keeping a stale closed-leaf ghost alive just
    because its two vertical edges sit near the open jambs.
    """
    h, w = depth.shape
    lb, lt, rt, rb = camera[0], camera[1], camera[2], camera[3]
    fracs = np.linspace(.22, .78, 5)
    points = []
    for s in fracs:
        left_edge = (1. - s) * lb + s * lt
        right_edge = (1. - s) * rb + s * rt
        for t in fracs:
            points.append((1. - t) * left_edge + t * right_edge)
    pts = np.asarray(points, dtype=float)
    if not np.isfinite(pts).all() or np.any(pts[:, 2] <= .15):
        return False
    pixels = pts @ k.T
    uv = np.floor(pixels[:, :2] / pixels[:, 2, None]).astype(int)
    supported = 0
    visible = 0
    for (u, v), point in zip(uv, pts):
        if not (0 <= u < w and 0 <= v < h):
            continue
        visible += 1
        d = float(depth[v, u])
        if math.isfinite(d) and d > .25 and abs(d - point[2]) <= max(.08, .04 * point[2]):
            supported += 1
    return visible >= 6 and supported >= max(6, .55 * visible)


def project_measured_doors(frames,packet,now,*,field='doors',poses=None):
    """Track recent jambs with current depth for display and place identity.

    Reproject measured jamb endpoints into the latest calibrated RGB-D frame.
    Bridge a missed detector update without freezing old pixel positions.
    Reprojection provides no new evidence that the aperture is clear.
    """
    if packet is None or not 0<=now-packet[-1]<2.:return []
    h,w=packet[0].shape[:2];k=packet[2]
    try:fixed_to_optical=np.linalg.inv(packet[3])
    except np.linalg.LinAlgError:return []
    result=[]
    for frame in reversed(list(frames)):
        if not 0<=now-frame['received_at']<4.:continue
        for door in frame.get(field,[]):
            points=_rebased_frame_outline(door,poses=poses)
            if points is None or points.shape!=(4,3) or not np.isfinite(points).all():continue
            if any(_same_display_door(door, existing) for existing in result):continue
            camera=np.column_stack((points,np.ones(4)))@fixed_to_optical.T
            if np.any(camera[:,2]<.15):continue
            # Closed-leaf candidates require interior plane depth agreement so
            # opening the door immediately drops stale closed-leaf ghosts.
            if _is_closed_leaf_entry(door):
                if not _interior_surface_supported(camera[:,:3],packet[1],k):continue
            else:
                # A missed asynchronous detection can persist only while BOTH jambs
                # still agree with the CURRENT depth image. Never hold old pixels.
                # Match portal_jambs_match_depth(..., allow_inner=True): when an open
                # doorway's slanted outer frame_outline_3d drifts into open air while its
                # calibrated inner uprights (jambs) sit cleanly on both physical doorposts,
                # corroborate against the inner uprights instead of blacking out live doors.
                if not _jambs_supported(camera[:, :3], packet[1], k):
                    inner_pts = _rebased_frame_outline(door, poses=poses, inner_uprights=True)
                    inner_ok = False
                    if inner_pts is not None and inner_pts.shape == (4, 3) and np.isfinite(inner_pts).all():
                        inner_cam = np.column_stack((inner_pts, np.ones(4))) @ fixed_to_optical.T
                        if np.all(inner_cam[:, 2] >= .15) and _jambs_supported(
                            inner_cam[:, :3], packet[1], k, span=(.25, .75)
                        ):
                            inner_ok = True
                            camera = inner_cam
                    if not inner_ok:
                        continue
            pixels=camera[:,:3]@k.T;uv=pixels[:,:2]/pixels[:,2,None]/[w,h]
            low,high=uv.min(axis=0),uv.max(axis=0)
            if high[0]<0 or high[1]<0 or low[0]>1 or low[1]>1:continue
            result.append({**door,'frame_outline':uv.tolist(),
                'bbox':np.clip([low[0],low[1],high[0],high[1]],0,1).tolist(),
                'visual_tracking':'rgbd_reprojected','capture_age_s':round(now-frame['received_at'],3)})
    return result


def portal_jambs_match_depth(portal, packet, now, *, allow_inner=False):
    """Require current depth at both registered jambs of a selected portal."""
    from nara_place_geometry import portal_frame_outline

    if not 0 <= now - packet[-1] < .8:
        return False
    try:
        fixed_to_optical = np.linalg.inv(packet[3])
    except np.linalg.LinAlgError:
        return False
    for inner in (False, True) if allow_inner else (False,):
        outline = portal_frame_outline(portal, inner_uprights=inner)
        if outline is None:
            continue
        camera = (np.column_stack((outline, np.ones(4))) @ fixed_to_optical.T)[:, :3]
        # Match a complete pair at the same depth tolerance. The opening
        # detector supplies the inner uprights independently of the overlay.
        if (np.isfinite(camera).all() and np.all(camera[:, 2] > .15)
                and _jambs_supported(camera, packet[1], packet[2], span=(.25, .75))):
            return True
    return False


def _jambs_supported(camera,depth,k,*,span=(.1,.9)):
    h,w=depth.shape
    half=max(3,round(w*.005))
    for bottom,top in ((camera[0],camera[1]),(camera[3],camera[2])):
        points=bottom[None,:]+np.linspace(*span,20)[:,None]*(top-bottom)[None,:]
        pixels=points@k.T;uv=np.floor(pixels[:,:2]/pixels[:,2,None]).astype(int)
        supported=0;visible=0
        for (u,v),point in zip(uv,points):
            if not (0<=u<w and 0<=v<h):continue
            visible+=1
            strip=depth[v,max(0,u-half):min(w,u+half+1)]
            agrees=np.isfinite(strip)&(strip>.25)&(np.abs(strip-point[2])<=max(.08,.04*point[2]))
            supported+=bool(agrees.any())
        if visible<6 or supported<max(6,.5*visible):return False
    return True


def separate_partial_apertures(doors, portals, packet, frame_id):
    """Keep a depth-corroborated outer frame when an interior edge looks like a new jamb."""
    from nara_place_geometry import partial_outer_frame, portal_frame_outline, same_outer_jambs

    rgb, depth, k, transform = packet[:4]
    measured, uncertain = [], {}
    confirmed = [portal for portal in portals if portal.get('tracking_status') == 'confirmed'
                 and portal.get('frame_id') == frame_id]
    if not doors or not confirmed:
        return doors, []
    try:
        inverse = np.linalg.inv(transform)
    except np.linalg.LinAlgError:
        return doors, []
    for door in doors:
        parents = [
            portal for portal in confirmed
            if partial_outer_frame(portal, door)
            or (door['width_m'] <= portal['width_m'] - .30 and same_outer_jambs(portal, door))
        ]
        if len(parents) != 1:
            measured.append(door)
            continue
        portal = parents[0]
        outline = portal_frame_outline(portal)
        if outline is None:
            measured.append(door)
            continue
        camera = np.column_stack((outline, np.ones(4))) @ inverse.T
        camera = camera[:, :3]
        if np.any(camera[:, 2] <= .15) or not _jambs_supported(camera, depth, k):
            measured.append(door)
            continue
        pixels = camera @ k.T
        uv = pixels[:, :2] / pixels[:, 2, None] / [rgb.shape[1], rgb.shape[0]]
        bbox = np.clip([*uv.min(axis=0), *uv.max(axis=0)], 0., 1.).tolist()
        uncertain[portal['id']] = {**{key: portal[key] for key in ('id', 'x', 'y', 'yaw', 'frame_id')},
            'source': door['source'], 'component': 'door_frame', 'state': 'opening_uncertain',
            'measurement_state': 'unconfirmed', 'frame_geometry_status': 'jamb_depth_measured',
            'frame_outline_3d': outline.tolist(), 'frame_outline': uv.tolist(), 'bbox': bbox}
    return measured, list(uncertain.values())


def _same_plane_orientation(first, second):
    if all(isinstance(item.get('yaw'), (int, float)) and math.isfinite(item['yaw']) for item in (first, second)):
        return abs(math.sin(first['yaw'] - second['yaw'])) < .35
    return True


def bind_door_ids(doors,candidates,frames,portals,frame_id):
    """Associate display observations, without promoting uncertain apertures.

    Metric memory IDs take precedence; unmatched jambs keep a short-lived ID
    across detector frames. Partial-to-full reopening within a unique confirmed
    outer frame retains that portal ID cleanly. No world inventory is used.
    """
    import uuid
    from nara_place_geometry import (
        canonical_portal_cluster,
        compatible_portal_geometry,
        dominant_reopened_portal,
        is_confirmed_slam_drift_cluster,
        matching_portals,
        partial_outer_frame,
        same_outer_jambs,
    )
    previous=[d for f in frames for d in [*f.get('doors',[]),*f.get('door_candidates',[])]]
    confirmed_local=[portal for portal in portals
                     if portal.get('frame_id')==frame_id and portal.get('tracking_status')=='confirmed']
    for door in [*doors,*candidates]:
        if not all(isinstance(door.get(k),(float,int)) for k in ('x','y')):continue
        nearby=matching_portals(door,portals,frame_id)
        if (not nearby and door.get('component') == 'door_frame'
                and door.get('frame_geometry_status') == 'jamb_depth_measured'):
            nearby = [portal for portal in confirmed_local if same_outer_jambs(door, portal)]
        if (not nearby and isinstance(door.get('width_m'), (int, float)) and math.isfinite(door['width_m'])
                and door.get('frame_outline_3d') is not None):
            # Preserve portal identity when a confirmed partially open portal
            # reopens wider inside the same unique outer frame (without merging
            # ambiguous overlapping confirmed portals).
            family = [portal for portal in confirmed_local
                      if same_outer_jambs(door, portal) or partial_outer_frame(door, portal)]
            if (len(family) == 1
                    and isinstance(family[0].get('width_m'), (int, float))
                    and door['width_m'] > family[0]['width_m']
                    and _same_plane_orientation(door, family[0])):
                nearby = family
                door['reopened_from_partial'] = True
        if len(nearby)==1:
            door['id']=nearby[0]['id']
        elif len(nearby)>1:
            canonical = (
                canonical_portal_cluster(door, nearby)
                if is_confirmed_slam_drift_cluster(nearby)
                else dominant_reopened_portal(door, nearby)
            )
            if canonical is not None:
                door['id'] = canonical['id']
            elif not door.get('id') or door['id'].startswith('portal-'):
                matches=[d for d in previous if str(d.get('id','')).startswith('jamb-') and d.get('frame_id')==frame_id
                         and math.hypot(d.get('x',math.inf)-door['x'],d.get('y',math.inf)-door['y'])<.35
                         and _same_plane_orientation(door, d)
                         and (not all('width_m' in item for item in (d,door)) or compatible_portal_geometry(door,d))]
                door['id']=min(matches,key=lambda p:math.hypot(p['x']-door['x'],p['y']-door['y']))['id'] if matches else 'jamb-'+uuid.uuid4().hex[:12]
        elif not door.get('id') or door['id'].startswith('portal-'):
            matches=[d for d in previous if str(d.get('id','')).startswith('jamb-') and d.get('frame_id')==frame_id
                     and math.hypot(d.get('x',math.inf)-door['x'],d.get('y',math.inf)-door['y'])<.35
                     and _same_plane_orientation(door, d)
                     and (not all('width_m' in item for item in (d,door)) or compatible_portal_geometry(door,d))]
            door['id']=min(matches,key=lambda p:math.hypot(p['x']-door['x'],p['y']-door['y']))['id'] if matches else 'jamb-'+uuid.uuid4().hex[:12]
        door['frame_id']=frame_id


def door_camera_view(mapping,now):
    """Shared current door observations for HMI and dialogue; no actuation.

    Caller holds mapping.lock. Raw boxes expire at the original registration
    budget; longer holds require reprojection and new depth corroboration.
    """
    frame=getattr(mapping,'detection_preview',None)
    if not isinstance(frame, dict) or 'received_at' not in frame:return {'doors':[],'door_candidates':[],'valid':False,'age_s':None}
    age=now-frame['received_at']
    with mapping.memory.lock:
        pose=list(mapping.memory.latest_pose) if getattr(mapping.memory,'latest_pose',None) is not None else None
        portals_by_id={
            p['id']: dict(p) for p in getattr(mapping.memory, 'portals', ())
            if isinstance(p, dict) and p.get('id')
        }
    valid=overlay_matches_pose(frame.get('capture_pose'),pose,age)
    frames=getattr(mapping,'detection_frames',[frame]);packet=getattr(mapping,'packet',None)
    poses=getattr(mapping,'slam_poses',None)
    measured=project_measured_doors(frames,packet,now,poses=poses)
    candidates=project_measured_doors(frames,packet,now,field='door_candidates',poses=poses)
    packet_fresh=False
    if packet is not None and 0<=now-packet[-1]<2.:
        try:
            np.linalg.inv(packet[3])
            packet_fresh=True
        except (np.linalg.LinAlgError,IndexError,TypeError,ValueError):
            packet_fresh=False
    if valid:
        # Merge valid-pose entries that lacked a reprojectable 3D outline (or
        # when no fresh depth packet exists), without resurrecting contours
        # explicitly disproved by current depth in project_measured_doors.
        for door in frame.get('doors',[]):
            if any(_same_display_door(door,existing) for existing in measured):continue
            if packet_fresh and _rebased_frame_outline(door,poses=poses) is not None:continue
            measured.append(door)
        for cand in frame.get('door_candidates',[]):
            if any(_same_display_door(cand,existing) for existing in candidates):continue
            if packet_fresh and _rebased_frame_outline(cand,poses=poses) is not None:continue
            candidates.append(cand)
    candidates=[d for d in candidates if d.get('current_depth_verified') or d.get('source')=='yolo_rgbd_frame' or
        d.get('state') in {'closed_hypothesis','glass_hypothesis'} or d.get('frame_geometry_status')=='jamb_depth_measured']
    # A new closed/uncertain observation replaces an older open annotation, and
    # vice versa. Duplicate historical fields must not double the door count.
    merged=[]
    for kind,door in sorted([('doors',d) for d in measured]+[('door_candidates',d) for d in candidates],
                           key=lambda item:item[1].get('capture_age_s',age)):
        if any(_same_display_door(door, old) for _,old in merged):continue
        merged.append((kind,door))

    inspecting_ids = (
        mapping._active_door_inspection_ids()
        if hasattr(mapping, '_active_door_inspection_ids') else set()
    )
    closed_door_ids = set()
    if hasattr(mapping, '_closed_doors_snapshot'):
        try:
            closed_list = mapping._closed_doors_snapshot(dict(poses or {}))
        except Exception:
            closed_list = []
    elif hasattr(getattr(mapping, 'closed_doors', None), 'snapshot'):
        try:
            closed_list = mapping.closed_doors.snapshot(dict(poses or {}))
        except Exception:
            closed_list = []
    else:
        closed_list = []
    fixed_frame = getattr(mapping, 'fixed_frame', None)
    active_closed_by_id = {}
    for rec in closed_list:
        if not isinstance(rec, dict):
            continue
        if fixed_frame is not None and rec.get('frame_id') not in {None, fixed_frame}:
            continue
        rec_age = rec.get('semantic_age_s', rec.get('age_s'))
        if rec_age is None or not (0. <= rec_age < 120.):
            continue
        if rec.get('id'):
            active_closed_by_id[rec['id']] = rec
        if rec.get('state') in {'closed_hypothesis', 'glass_hypothesis'} or rec.get('source') == 'rgbd_blocking_surface':
            if rec.get('id'):
                closed_door_ids.add(rec['id'])
            if rec.get('observed_portal_id'):
                closed_door_ids.add(rec['observed_portal_id'])

    merged = _deduplicate_frame_leaf_pairs(merged, closed_by_id=active_closed_by_id, pose=pose)

    get_ev = getattr(mapping, 'get_opening_evidence', None)
    enriched_doors, enriched_candidates = [], []
    active_packet = packet if packet_fresh else None
    for kind, door in merged:
        ev = None
        door_id = door.get('id')
        if callable(get_ev) and door_id:
            ev = get_ev(door, now=now)
        if ev is None and door_id and door_id in portals_by_id:
            cand_ev = portals_by_id[door_id].get('opening_evidence')
            if isinstance(cand_ev, dict):
                ev_gen = cand_ev.get('generation')
                map_gen = getattr(mapping, 'generation', None)
                ev_frame = cand_ev.get('frame_id')
                if ((map_gen is None or ev_gen is None or ev_gen == map_gen)
                        and (fixed_frame is None or ev_frame is None or ev_frame == fixed_frame)):
                    ev = cand_ev
        if ev is None and isinstance(door.get('opening_evidence'), dict):
            ev = door['opening_evidence']
        if ev is None and kind == 'doors' and not door.get('blocking_surface_measured') and portals_by_id:
            try:
                from nara_place_geometry import compatible_portal_geometry
                map_gen = getattr(mapping, 'generation', None)
                for p_rec in portals_by_id.values():
                    if fixed_frame is not None and p_rec.get('frame_id') not in {None, fixed_frame}:
                        continue
                    sib_ev = (
                        get_ev(p_rec, now=now) if callable(get_ev) else None
                    ) or p_rec.get('opening_evidence')
                    if not (
                        isinstance(sib_ev, dict)
                        and sib_ev.get('status') == 'open_confirmed'
                        and sib_ev.get('blocking_surface_measured') is False
                        and (map_gen is None or sib_ev.get('generation') is None or sib_ev.get('generation') == map_gen)
                        and (fixed_frame is None or sib_ev.get('frame_id') is None or sib_ev.get('frame_id') == fixed_frame)
                    ):
                        continue
                    if compatible_portal_geometry(door, p_rec):
                        ev = sib_ev
                        break
            except Exception:
                pass
        opening_status = classify_door_opening_status(
            door,
            packet=active_packet,
            now=now,
            opening_evidence=ev,
            inspecting_ids=inspecting_ids,
            closed_door_ids=closed_door_ids,
        )
        item = {**door, 'opening_status': opening_status, 'door_status': opening_status}
        if opening_status == 'open_confirmed':
            item['aperture_state'] = 'open_confirmed'
            item['leaf_state'] = 'open'
            item['state'] = 'open_confirmed'
        elif opening_status == 'verifying':
            item['aperture_state'] = 'verifying'
        elif opening_status == 'closed_or_glass':
            item['aperture_state'] = 'closed_or_glass'
            if (door.get('glass_hypothesis') is True
                    or door.get('state') == 'glass_hypothesis'
                    or (isinstance(ev, dict) and (ev.get('glass_hypothesis') is True or ev.get('glass_barrier_detected') is True))):
                item['glass_detected'] = True
        if ev is not None:
            summary_keys = (
                'source', 'leaf_state', 'status', 'hypothesis', 'stamp_s',
                'camera_range_m', 'incidence_deg', 'clear_ratio', 'blocking_surface_measured',
            )
            item['opening_evidence'] = {k: ev[k] for k in summary_keys if k in ev}
        if kind == 'doors':
            enriched_doors.append(item)
        else:
            enriched_candidates.append(item)

    return {'doors':enriched_doors,
            'door_candidates':enriched_candidates,
            'valid':valid,'age_s':age}


MIN_OBJECT_TOP_Z_M = 0.12
MAX_OBJECT_BOTTOM_Z_M = 2.15
MAX_OBJECT_MEDIAN_Z_M = 2.30
MAX_FLAT_OVERHEAD_Z_M = 2.00
MAX_FLAT_OVERHEAD_SPAN_M = 0.12
MAX_TOP_STRIP_BOTTOM_Z_M = 2.00
SELF_BODY_NEAR_RANGE_M = 0.90
SELF_BODY_LOW_Z_M = 0.45
SELF_BODY_FOOTPRINT_FWD_M = 1.00
SELF_BODY_FOOTPRINT_LAT_M = 0.48
SELF_BODY_FOOTPRINT_MAX_Z_M = 0.92


def is_valid_object_elevation(points_3d, transform, *, bbox=None):
    """Reject ceiling strips, flat floor patches, and self-wheelchair footrest/body boxes.

    Purely calibrated sensor-frame 3D geometry gated on an upright floor-
    referenced camera (>= 0.5 m above z=0 floor). Never uses labels or world
    names; preserves floor-standing furniture and eye-level wall landmarks.
    """
    from nara_place_geometry import _floor_referenced_camera

    if not _floor_referenced_camera(transform):
        return True
    try:
        pts = np.asarray(points_3d, dtype=float)
    except (TypeError, ValueError):
        return False
    if pts.ndim != 2 or pts.shape[1] < 3 or len(pts) < 4:
        return False
    finite = np.isfinite(pts[:, :3]).all(axis=1)
    pts_ok = pts[finite, :3]
    if len(pts_ok) < 4:
        return False
    z = pts_ok[:, 2]
    z_p10, z_med, z_p90 = (float(v) for v in np.percentile(z, (10, 50, 90)))
    # Flat floor tiles, thresholds, baseboard reflections, and floor-dominated patches.
    if z_p90 <= MIN_OBJECT_TOP_Z_M:
        return False
    if z_med <= 0.08 and z_p90 <= 0.25:
        return False
    # Ceiling beams, LED fixtures, lintels, soffits, and overhead ceiling panels.
    if z_p10 >= MAX_OBJECT_BOTTOM_Z_M:
        return False
    if z_med >= MAX_OBJECT_MEDIAN_Z_M and z_p10 >= 1.95:
        return False
    # Horizontal dropped ceiling slab / beam underside even slightly below 2.15 m.
    if z_med >= MAX_FLAT_OVERHEAD_Z_M and (z_p90 - z_p10) <= MAX_FLAT_OVERHEAD_SPAN_M:
        return False
    # Self-wheelchair footrest / legrest / chassis close in front of camera.
    tf_arr = np.asarray(transform, dtype=float)
    cam_pos = tf_arr[:3, 3]
    delta = pts_ok - cam_pos
    horiz_dist = np.hypot(delta[:, 0], delta[:, 1])
    cam_z = delta @ tf_arr[:3, 2]
    near_med = min(float(np.median(horiz_dist)), float(np.median(np.abs(cam_z))))
    if near_med < SELF_BODY_NEAR_RANGE_M and z_med <= SELF_BODY_LOW_Z_M:
        return False
    # Bottom-pinned self-body envelope (footrest / joystick / armrest inside wheelchair footprint)
    # and thin overhead strips pinned to the very top edge of the camera image.
    if bbox is not None and len(bbox) == 4:
        try:
            _, top, _, bottom = (float(v) for v in bbox)
            if math.isfinite(top) and math.isfinite(bottom):
                if top <= 0.04 and bottom <= 0.25 and z_p10 >= MAX_TOP_STRIP_BOTTOM_Z_M:
                    return False
                if bottom >= 0.88 and top >= 0.65 and z_p90 <= SELF_BODY_FOOTPRINT_MAX_Z_M:
                    fwd_xy = tf_arr[:2, 2]
                    fwd_norm = float(np.linalg.norm(fwd_xy))
                    if fwd_norm > 1e-6:
                        fwd_u = fwd_xy / fwd_norm
                        right_u = np.array([fwd_u[1], -fwd_u[0]], dtype=float)
                        fwd_med = float(np.median(delta[:, :2] @ fwd_u))
                        lat_med = float(np.median(delta[:, :2] @ right_u))
                        if -0.25 <= fwd_med <= SELF_BODY_FOOTPRINT_FWD_M and abs(lat_med) <= SELF_BODY_FOOTPRINT_LAT_M:
                            return False
        except (TypeError, ValueError):
            pass
    return True


def proposal_has_valid_object_elevation(bbox, depth, k, transform):
    """Validate that calibrated RGB-D returns inside bbox are not ceiling/floor/ego noise."""
    from nara_mapping import project_pixels
    from nara_place_geometry import _floor_referenced_camera

    if is_wheelchair_ego_body_bbox(bbox, depth=depth):
        return False
    if depth is None or k is None or transform is None or not _floor_referenced_camera(transform):
        return True
    try:
        l, t, r, b = (float(v) for v in bbox)
        if not all(math.isfinite(v) for v in (l, t, r, b)):
            return False
        l, t = max(0., min(1., l)), max(0., min(1., t))
        r, b = max(0., min(1., r)), max(0., min(1., b))
        if not (l < r and t < b):
            return False
        clipped_bbox = [l, t, r, b]
        k_arr = np.asarray(k, dtype=float)
        tf_arr = np.asarray(transform, dtype=float)
        if (
            k_arr.shape != (3, 3)
            or tf_arr.shape != (4, 4)
            or not np.isfinite(k_arr).all()
            or not np.isfinite(tf_arr).all()
            or min(k_arr[0, 0], k_arr[1, 1]) <= 0.
        ):
            return True
        h, w = depth.shape
        if h <= 0 or w <= 0:
            return True
        for inset in (0.10, 0.0):
            x0 = max(0, int((l + inset * (r - l)) * w))
            x1 = min(w, int((r - inset * (r - l)) * w))
            y0 = max(0, int((t + inset * (b - t)) * h))
            y1 = min(h, int((b - inset * (b - t)) * h))
            if x1 <= x0 or y1 <= y0:
                continue
            step = max(1, math.ceil(max(x1 - x0, y1 - y0) / 32))
            v, u = np.mgrid[y0:y1:step, x0:x1:step]
            z = depth[v, u]
            valid = np.isfinite(z) & (z >= 0.25) & (z <= 8.0)
            if int(np.count_nonzero(valid)) >= 8:
                z_vals = z[valid]
                near = float(np.percentile(z_vals, 30))
                fg = np.abs(z_vals - near) <= max(0.20, 0.08 * near)
                if int(np.count_nonzero(fg)) >= 6:
                    u_sel = u[valid][fg]
                    v_sel = v[valid][fg]
                    z_sel = z_vals[fg]
                else:
                    u_sel = u[valid]
                    v_sel = v[valid]
                    z_sel = z_vals
                pts = project_pixels(u_sel, v_sel, z_sel, k_arr, tf_arr)
                return is_valid_object_elevation(pts, tf_arr, bbox=clipped_bbox)
        # Never fail-open for an ungrounded bottom-strip box whose near-clipped
        # wheelchair footrest pixels yielded < 8 valid depth returns.
        if b >= 0.90 and t >= 0.70:
            return False
        return True
    except (TypeError, ValueError, IndexError):
        return True


def project_grounded_objects(objects,packet,now,poses=None,*,include_single_view=False):
    """Current-depth-checked projection of measured surfaces, no motor authority.

    Hidden/removed surfaces must not retain a floating visual annotation.
    Labels remain hypotheses even after geometry has support in distinct views.
    """
    if packet is None or not 0<=now-packet[-1]<.6:return []
    _,depth,k,transform,_,_=packet;h,w=depth.shape
    try:inverse=np.linalg.inv(transform)
    except np.linalg.LinAlgError:return []
    result=[]
    nearest=sorted(objects,key=lambda o:(o['x']-transform[0,3])**2+(o['y']-transform[1,3])**2)[:40]
    for obj in nearest:
        supported=obj.get('semantic_status') in {'multi_view_supported','human_confirmed'}
        hypothesis=include_single_view and obj.get('semantic_status') in {'vlm_proposal','detector_proposal'}
        if not (supported or hypothesis) or obj.get('label_conflict'):continue
        clouds=[]
        evidence=obj.get('instance_evidence') or obj.get('table_surface_evidence',[])
        for patch in evidence:
            points=np.asarray(patch.get('points'),float)
            if points.ndim!=2 or points.shape[1]!=3 or not np.isfinite(points).all():continue
            anchor=patch.get('anchor')
            if anchor and poses and anchor['id'] in poses:
                old=anchor['pose'];new=poses[anchor['id']];angle=new['yaw']-old['yaw'];c,s=math.cos(angle),math.sin(angle)
                points=points.copy();points[:,:2]=(points[:,:2]-[old['x'],old['y']])@np.array([[c,s],[-s,c]])+[new['x'],new['y']]
            clouds.append(points)
        if not clouds:continue
        world_points=np.concatenate(clouds)
        if not is_valid_object_elevation(world_points,transform):continue
        camera=np.column_stack((world_points,np.ones(len(world_points))))@inverse.T
        in_front=camera[:,2]>.25
        camera=camera[in_front];world_points=world_points[in_front]
        if len(camera)<8:continue
        pixels=camera[:,:3]@k.T;uv=pixels[:,:2]/pixels[:,2,None]
        inside=(uv[:,0]>=0)&(uv[:,0]<w)&(uv[:,1]>=0)&(uv[:,1]<h)
        uv=uv[inside];camera=camera[inside];world_points=world_points[inside]
        if len(camera)<8:continue
        indices=np.floor(uv).astype(int);current=depth[indices[:,1],indices[:,0]]
        agrees=np.isfinite(current)&(np.abs(current-camera[:,2])<=np.maximum(.07,.03*camera[:,2]))
        uv=uv[agrees]
        if len(uv)<8:continue
        low,high=np.percentile(uv,[2,98],axis=0)/[w,h]
        if np.any(high-low<.005):continue
        bbox=np.clip([*low,*high],0,1).tolist()
        if not is_valid_object_elevation(world_points[agrees],transform,bbox=bbox):continue
        result.append({'id':obj['id'],'label':obj['label'],'bbox':bbox,
            'depth_m':float(np.median(camera[agrees,2])),
            'source':'rgbd_multiview' if supported else 'rgbd_single_view','views':len(obj.get('independent_evidence_ids',evidence)),
            'status':'geometry_supported_class_hypothesis'})
    return result


def merge_object_previews(detections,grounded):
    from nara_object_grounding import category_key
    # Display-only suppression of overlapping fragments on the same currently
    # measured surface. Keep map IDs/evidence unchanged: overlap is not identity.
    result=[]
    for obj in sorted(grounded,key=lambda o:(o.get('source')=='rgbd_multiview',o.get('views',0)),reverse=True):
        duplicate=False
        for shown in result:
            if category_key(obj['label'])!=category_key(shown['label']):continue
            z,other=obj.get('depth_m'),shown.get('depth_m')
            if z is None or other is None or not np.isfinite([z,other]).all():continue
            if abs(z-other)>max(.12,.03*min(z,other)):continue
            a,b=np.asarray(obj['bbox'],float),np.asarray(shown['bbox'],float)
            intersection=float(np.prod(np.maximum(0,np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2]))))
            area=float(np.prod(a[2:]-a[:2]));other_area=float(np.prod(b[2:]-b[:2]))
            union=area+other_area-intersection
            if union>0 and (intersection/union>.55 or intersection/max(1e-9,min(area,other_area))>.85):
                duplicate=True;break
        if not duplicate:result.append(obj)
    for detection in detections:
        a=np.asarray(detection['bbox'],float)
        duplicate=False
        for obj in result:
            if category_key(obj['label'])!=category_key(detection['label']):continue
            b=np.asarray(obj['bbox'],float);area=np.maximum(0,np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2]))
            intersection=float(np.prod(area));union=float(np.prod(a[2:]-a[:2])+np.prod(b[2:]-b[:2])-intersection)
            if union>0 and intersection/union>.25:duplicate=True;break
        if not duplicate:result.append(detection)
    return result


def _cv_worker_main(conn, config):
    """Persistent lightweight CPU vision worker isolated from the gateway Python GIL.

    Imports only pure CV/numpy modules (no rclpy/FastAPI/PyTorch), runs at
    reduced OS nice priority and bounded OpenCV thread count so the gateway
    safety_lease control loop never stalls behind OpenCV/ONNX CPU bursts.
    """
    import sys

    scripts_dir = config.get('scripts_dir') if isinstance(config, dict) else None
    if scripts_dir and scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    try:
        os.nice(2)
    except OSError:
        pass
    try:
        cv2.setNumThreads(max(1, min(2, (os.cpu_count() or 2) // 2)))
    except Exception:
        pass

    door_detector = None
    yolox_detector = None
    yolox_path_loaded = None
    last_rgb = (None, None)

    def _get_door_detector():
        nonlocal door_detector
        if door_detector is None:
            from nara_door_vision import DoorVisionDetector
            door_detector = DoorVisionDetector()
        return door_detector

    def _get_yolox(path_str, threshold):
        nonlocal yolox_detector, yolox_path_loaded
        from nara_object_detector import YoloXDetector
        resolved = str(path_str) if path_str else None
        if yolox_detector is None or yolox_path_loaded != resolved:
            yolox_detector = YoloXDetector(path=resolved, threshold=threshold)
            yolox_path_loaded = resolved
        else:
            yolox_detector.threshold = float(threshold)
            yolox_detector.status['threshold'] = float(threshold)
        return yolox_detector

    while True:
        try:
            if not conn.poll(1.0):
                continue
            message = conn.recv()
        except (EOFError, OSError, BrokenPipeError):
            break
        if not isinstance(message, tuple) or len(message) != 2:
            continue
        cmd, payload = message
        if cmd == 'shutdown':
            try:
                conn.send({'ok': True})
            except Exception:
                pass
            break
        try:
            if cmd == 'ping':
                conn.send({'ok': True, 'pid': os.getpid()})
            elif cmd == 'detect_frame':
                rgb = payload['rgb']
                depth = payload['depth']
                k = payload['k']
                transform = payload['transform']
                stamp_s = payload['stamp_s']
                last_rgb = (stamp_s, rgb)
                det = _get_door_detector()
                doors = det.detect(rgb, depth, k, transform)
                candidates = list(det.visual_candidates)
                blocked_frames = list(getattr(det, 'blocked_frames', ()))
                objects = None
                obj_error = None
                obj_status = None
                if payload.get('run_objects'):
                    from nara_object_detector import is_indoor_assistive_label
                    from nara_object_grounding import mark_proposal_persistence
                    yx = _get_yolox(payload.get('yolox_path'), payload.get('object_threshold', 0.38))
                    raw = yx.detect(rgb)
                    obj_status = dict(yx.status)
                    obj_error = obj_status.get('error') if obj_status.get('state') == 'unavailable' else None
                    model_tag = payload.get('model_name') or 'yolox_s_coco'
                    formatted = [
                        mark_proposal_persistence({
                            'label': str(item['label']),
                            'class_name': item.get('class_name'),
                            'confidence': round(float(item.get('score', 0.0)), 3),
                            'bbox': list(item['bbox']),
                            'source': 'yolox_object',
                            'model': model_tag,
                            'status': 'visual_hypothesis',
                        })
                        for item in raw
                        if is_indoor_assistive_label(item.get('label'), item.get('class_name'))
                        and not is_wheelchair_ego_body_bbox(item.get('bbox'), depth=depth)
                    ]
                    objects = [
                        d for d in formatted
                        if (d.get('dynamic') is True and not is_wheelchair_ego_body_bbox(d.get('bbox'), depth=depth))
                        or proposal_has_valid_object_elevation(d.get('bbox'), depth, k, transform)
                    ]
                    objects = filter_doorframe_false_objects(objects, doors, candidates, depth=depth)
                ramps = ()
                handrails = ()
                if payload.get('run_ramps'):
                    try:
                        from nara_open_vocab_perception import detect_handrails_rgbd, detect_ramp_plane_rgbd
                        ramp_hit = detect_ramp_plane_rgbd(depth, k, transform)
                        if ramp_hit is not None:
                            ramps = (ramp_hit,)
                            handrails = tuple(detect_handrails_rgbd(depth, k, transform))
                    except Exception:
                        ramps = ()
                        handrails = ()
                raw_jpeg = None
                if payload.get('want_raw_jpeg'):
                    ok, encoded = cv2.imencode('.jpg', cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
                    raw_jpeg = encoded.tobytes() if ok else None
                conn.send({
                    'ok': True,
                    'doors': doors,
                    'visual_candidates': candidates,
                    'blocked_frames': blocked_frames,
                    'door_profile': det.profile,
                    'door_error': det.error,
                    'objects': objects,
                    'object_error': obj_error,
                    'object_status': obj_status,
                    'ramps': list(ramps),
                    'handrails': list(handrails),
                    'raw_jpeg': raw_jpeg,
                })
            elif cmd == 'detect_objects':
                from nara_object_detector import is_indoor_assistive_label
                yx = _get_yolox(payload.get('yolox_path'), payload.get('threshold', 0.38))
                raw_props = yx.detect(payload['rgb'])
                proposals = [
                    p for p in raw_props
                    if is_indoor_assistive_label(p.get('label'), p.get('class_name'))
                    and not is_wheelchair_ego_body_bbox(p.get('bbox'))
                ]
                conn.send({'ok': True, 'proposals': proposals, 'status': dict(yx.status)})
            elif cmd == 'annotate_cached':
                stamp_s = payload['stamp_s']
                rgb = last_rgb[1] if last_rgb[0] == stamp_s and last_rgb[1] is not None else payload.get('rgb_fallback')
                if rgb is None:
                    conn.send({'ok': False, 'error': 'rgb_not_cached'})
                else:
                    jpeg = annotate(
                        rgb,
                        payload.get('doors', ()),
                        payload.get('objects', ()),
                        stamp_s,
                        payload.get('door_candidates', ()),
                        ramps=payload.get('ramps', ()),
                        handrails=payload.get('handrails', ()),
                    )
                    conn.send({'ok': True, 'jpeg': jpeg})
            else:
                conn.send({'ok': False, 'error': f'unknown_cmd:{cmd}'})
        except Exception as exc:
            try:
                conn.send({'ok': False, 'error': f'{type(exc).__name__}: {str(exc)[:160]}'})
            except Exception:
                break


class IsolatedCVWorker:
    """Spawn-context subprocess host for GIL-free door/YOLOX/ramp/JPEG CPU work."""

    def __init__(self, *, timeout_s=25.0, cold_timeout_s=45.0):
        import multiprocessing
        import threading

        self._ctx = multiprocessing.get_context('spawn')
        self._lock = threading.Lock()
        self._proc = None
        self._conn = None
        self._closed = False
        self._warm = False
        self._respawns = 0
        self._last_error = None
        self._timeout_s = float(timeout_s)
        self._cold_timeout_s = max(float(cold_timeout_s), float(timeout_s))
        self._scripts_dir = str(Path(__file__).resolve().parent)

    def _start_locked(self):
        if self._closed:
            raise RuntimeError('IsolatedCVWorker is closed')
        if self._proc is not None and self._proc.is_alive() and self._conn is not None:
            return
        had_prior = self._proc is not None
        self._cleanup_locked()
        parent_conn, child_conn = self._ctx.Pipe(duplex=True)
        proc = self._ctx.Process(
            target=_cv_worker_main,
            args=(child_conn, {'scripts_dir': self._scripts_dir}),
            name='nara-cv-worker',
            daemon=True,
        )
        proc.start()
        child_conn.close()
        self._proc = proc
        self._conn = parent_conn
        self._warm = False
        if had_prior:
            self._respawns += 1

    def _cleanup_locked(self):
        conn = self._conn
        proc = self._proc
        self._conn = None
        self._proc = None
        self._warm = False
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
        if proc is not None:
            try:
                if proc.is_alive():
                    proc.terminate()
                    proc.join(timeout=0.5)
                if proc.is_alive():
                    proc.kill()
                    proc.join(timeout=0.5)
            except Exception:
                pass

    @property
    def pid(self):
        proc = self._proc
        return proc.pid if proc is not None and proc.is_alive() else None

    @property
    def respawns(self):
        return int(self._respawns)

    @property
    def last_error(self):
        return self._last_error

    def is_busy(self) -> bool:
        return self._lock.locked()

    def _call(self, cmd, payload, *, timeout_s=None, nonblocking=False):
        if nonblocking:
            if not self._lock.acquire(blocking=False):
                return None
        else:
            self._lock.acquire()
        try:
            self._start_locked()
            wait_s = (
                float(timeout_s) if timeout_s is not None
                else (self._timeout_s if self._warm else self._cold_timeout_s)
            )
            try:
                self._conn.send((cmd, payload))
                if not self._conn.poll(wait_s):
                    self._last_error = f'timeout:{cmd}:{wait_s:.1f}s'
                    self._cleanup_locked()
                    raise TimeoutError(f'CV worker timed out on {cmd} after {wait_s:.1f}s')
                reply = self._conn.recv()
            except (EOFError, BrokenPipeError, OSError) as exc:
                self._last_error = f'{type(exc).__name__}:{cmd}'
                self._cleanup_locked()
                raise
            if not isinstance(reply, dict) or not reply.get('ok'):
                err = (reply or {}).get('error', f'CV worker error on {cmd}')
                self._last_error = str(err)[:160]
                raise RuntimeError(err)
            if cmd in {'detect_frame', 'detect_objects'}:
                self._warm = True
            self._last_error = None
            return reply
        finally:
            self._lock.release()

    def ping(self, *, timeout_s=5.0):
        return self._call('ping', {}, timeout_s=timeout_s)

    def detect_frame(
        self,
        rgb,
        depth,
        k,
        transform,
        stamp_s,
        *,
        run_objects=False,
        run_ramps=False,
        want_raw_jpeg=False,
        object_threshold=0.38,
        yolox_path=None,
        model_name='yolox_s_coco',
    ):
        return self._call('detect_frame', {
            'rgb': rgb,
            'depth': depth,
            'k': k,
            'transform': transform,
            'stamp_s': stamp_s,
            'run_objects': bool(run_objects),
            'run_ramps': bool(run_ramps),
            'want_raw_jpeg': bool(want_raw_jpeg),
            'object_threshold': float(object_threshold),
            'yolox_path': str(yolox_path) if yolox_path else None,
            'model_name': model_name,
        })

    def detect_objects(self, rgb, *, threshold=0.38, yolox_path=None):
        return self._call('detect_objects', {
            'rgb': rgb,
            'threshold': float(threshold),
            'yolox_path': str(yolox_path) if yolox_path else None,
        })

    def annotate_cached(self, stamp_s, doors, objects, door_candidates=(), *, ramps=(), handrails=(), rgb_fallback=None):
        reply = self._call('annotate_cached', {
            'stamp_s': stamp_s,
            'doors': doors,
            'objects': objects,
            'door_candidates': door_candidates,
            'ramps': list(ramps),
            'handrails': list(handrails),
            'rgb_fallback': rgb_fallback,
        })
        return reply.get('jpeg')

    def close(self):
        with self._lock:
            self._closed = True
            conn = self._conn
            proc = self._proc
            if conn is not None and proc is not None and proc.is_alive():
                try:
                    conn.send(('shutdown', {}))
                    conn.poll(0.5)
                except Exception:
                    pass
                try:
                    proc.join(timeout=1.0)
                except Exception:
                    pass
            self._cleanup_locked()
