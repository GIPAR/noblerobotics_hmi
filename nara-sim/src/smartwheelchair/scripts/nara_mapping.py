"""Reconstrução RGB-D incremental e propostas semânticas; não controla motores.

Contrato geométrico: depth em metros, intrínsecas calibradas e transformação
4x4 do frame óptico (direita, baixo, frente) para o frame fixo, no mesmo instante.
Este acumulador de voxels não faz SLAM, fechamento de loop ou preenchimento.
"""
from __future__ import annotations

from collections import OrderedDict
import math
import threading
from typing import Any

import numpy as np


def project_pixels(u, v, depth, k, optical_to_fixed):
    z = np.asarray(depth, dtype=float)
    points = np.column_stack(((np.asarray(u) - k[0, 2]) * z / k[0, 0],
                              (np.asarray(v) - k[1, 2]) * z / k[1, 1], z))
    return points @ optical_to_fixed[:3, :3].T + optical_to_fixed[:3, 3]


class RGBDMap:
    def __init__(self, voxel_m=0.10, max_voxels=60000, stride=8):
        if voxel_m <= 0 or max_voxels <= 0 or stride <= 0:
            raise ValueError("Parâmetros geométricos devem ser positivos")
        self.voxel_m, self.max_voxels, self.stride = voxel_m, max_voxels, stride
        self.lock = threading.RLock()
        self.voxels: OrderedDict = OrderedDict()
        self.objects: list[dict[str, Any]] = []
        self.version = 0
        self.frame_id = ""
        self.frames = 0
        self.last_stamp = 0.0

    def fuse(self, rgb, depth, k, optical_to_fixed, frame_id, stamp):
        if rgb.shape[:2] != depth.shape or k.shape != (3, 3) or optical_to_fixed.shape != (4, 4):
            raise ValueError("RGB, depth ou calibração incompatíveis")
        if not np.isfinite(k).all() or k[0, 0] <= 0 or k[1, 1] <= 0:
            raise ValueError("Intrínsecas inválidas")
        if not np.isfinite(optical_to_fixed).all():
            raise ValueError("Transformação inválida")
        v, u = np.mgrid[0:depth.shape[0]:self.stride, 0:depth.shape[1]:self.stride]
        z = depth[v, u]
        valid = np.isfinite(z) & (z >= 0.25) & (z <= 8.0)
        if not valid.any():
            return 0
        points = project_pixels(u[valid], v[valid], z[valid], k, optical_to_fixed)
        colors = rgb[v[valid], u[valid], :3].astype(float) / 255.0
        keys = np.floor(points / self.voxel_m).astype(np.int64)
        _, indices = np.unique(keys, axis=0, return_index=True)
        with self.lock:
            if self.frame_id and self.frame_id != frame_id:
                raise ValueError("Não mesclar observações em frames diferentes")
            self.frame_id = frame_id
            for i in indices:
                key = tuple(keys[i])
                value = np.r_[points[i], colors[i]]
                if key in self.voxels:
                    value = 0.5 * (self.voxels[key] + value)
                    self.voxels.move_to_end(key)
                self.voxels[key] = value
            while len(self.voxels) > self.max_voxels:
                self.voxels.popitem(last=False)
            self.frames += 1
            self.version += 1
            self.last_stamp = stamp
        return len(indices)

    def add_proposals(self, proposals, depth, k, optical_to_fixed, model, frame_id, stamp):
        added = []
        h, w = depth.shape
        for proposal in proposals[:12]:
            label = str(proposal.get("label", "")).strip()[:80]
            bbox = proposal.get("bbox", [])
            if not label or len(bbox) != 4:
                continue
            try:
                x1, y1, x2, y2 = map(float, bbox)
            except (TypeError, ValueError):
                continue
            if not all(math.isfinite(x) for x in (x1, y1, x2, y2)):
                continue
            if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
                continue
            # Região interna reduz contaminação por fundo; não substitui máscara.
            lo_x, hi_x = int((x1 * .8 + x2 * .2) * w), int((x1 * .2 + x2 * .8) * w)
            lo_y, hi_y = int((y1 * .8 + y2 * .2) * h), int((y1 * .2 + y2 * .8) * h)
            if hi_x <= lo_x or hi_y <= lo_y:
                continue
            v, u = np.mgrid[lo_y:hi_y:3, lo_x:hi_x:3]
            z = depth[v, u]
            valid = np.isfinite(z) & (z >= .25) & (z <= 8)
            if valid.sum() < 6:
                continue
            spread = float(np.percentile(z[valid], 75) - np.percentile(z[valid], 25))
            if spread > 1.0:
                continue
            points = project_pixels(u[valid], v[valid], z[valid], k, optical_to_fixed)
            position = np.median(points, axis=0)
            with self.lock:
                if self.frame_id and self.frame_id != frame_id:
                    raise ValueError("Frame semântico incompatível")
                self.frame_id = frame_id
                match = next((o for o in self.objects if o["label"].casefold() == label.casefold()
                              and np.linalg.norm(position - np.array([o["x"], o["y"], o["z"]])) < .6), None)
                if match:
                    match["observations"] += 1
                    match["stamp"] = stamp
                    match['sources']=list(dict.fromkeys(match.get('sources',['vlm'])+[proposal.get('source','vlm')]))
                    if proposal.get('score') is not None:match['detector_score']=proposal['score']
                    added.append(dict(match))
                    continue
                obj = {"id": f"object-{len(self.objects)+1}", "label": label,
                       "x": round(float(position[0]), 3), "y": round(float(position[1]), 3),
                       "z": round(float(position[2]), 3), "frame_id": frame_id,
                       "bbox": [x1, y1, x2, y2], "depth_iqr_m": round(spread, 3),
                       "geometry_status": "rgbd_measured", "semantic_status": "detector_proposal" if proposal.get('source')=='detector' else "vlm_proposal",
                       "sources":[proposal.get('source','vlm')],"detector_score":proposal.get('score'),
                       "accessibility": "unknown", "observations": 1, "model": model, "stamp": stamp}
                if len(self.objects) < 500:
                    self.objects.append(obj)
                    added.append(dict(obj))
        with self.lock:
            if added:
                self.version += 1
        return added

    def snapshot(self, limit=12000):
        with self.lock:
            values = list(self.voxels.values())
            step = max(1, math.ceil(len(values) / max(1, limit)))
            return {"version": self.version, "frame_id": self.frame_id, "voxel_m": self.voxel_m,
                    "frames": self.frames, "voxel_count": len(values), "stamp": self.last_stamp,
                    "points": [np.round(p, 3).tolist() for p in values[::step]],
                    "objects": [dict(o) for o in self.objects],
                    "geometry_method": "bounded_rgbd_voxel_fusion", "loop_closure": False}

    def review(self, object_id, decision, label=None):
        if decision not in {"human_confirmed", "human_rejected"}:
            raise ValueError("Decisão de revisão inválida")
        with self.lock:
            obj = next((o for o in self.objects if o['id'] == object_id), None)
            if obj is None:
                return False
            if label and label.strip():
                obj['original_label'] = obj.get('original_label', obj['label'])
                obj['label'] = label.strip()[:80]
            obj['semantic_status'] = decision
            # Revisar o rótulo não certifica a geometria nem a acessibilidade.
            self.version += 1
            return True

    def ply(self):
        with self.lock:
            values = list(self.voxels.values())
        header = ("ply\nformat ascii 1.0\n" + f"element vertex {len(values)}\n" +
                  "property float x\nproperty float y\nproperty float z\n" +
                  "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
        return header + "".join(f"{p[0]:.4f} {p[1]:.4f} {p[2]:.4f} "
                                 f"{int(p[3]*255)} {int(p[4]*255)} {int(p[5]*255)}\n" for p in values)
