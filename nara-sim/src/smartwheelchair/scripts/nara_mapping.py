"""Reconstrução RGB-D incremental e propostas semânticas; não controla motores.

Contrato geométrico: depth em metros, intrínsecas calibradas e transformação
4x4 do frame óptico (direita, baixo, frente) para o frame fixo, no mesmo instante.
Este acumulador de voxels não faz SLAM, fechamento de loop ou preenchimento.
"""
from __future__ import annotations

from collections import OrderedDict
import itertools
import math
import threading
from typing import Any

import numpy as np

try:
    from core import fast_kernels as _fast_kernels
except ImportError:
    _fast_kernels = None


def transform_matrix(t):
    q = t.transform.rotation
    p = t.transform.translation
    raw = (q.x, q.y, q.z, q.w, p.x, p.y, p.z)
    if any(isinstance(v, bool) for v in raw):
        raise ValueError("Transformação TF inválida")
    try:
        x, y, z, w, tx, ty, tz = (float(v) for v in raw)
    except (TypeError, ValueError) as exc:
        raise ValueError("Transformação TF inválida") from exc
    if not all(math.isfinite(v) for v in (x, y, z, w, tx, ty, tz)):
        raise ValueError("Transformação TF não finita")
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if not math.isfinite(norm) or abs(norm - 1.0) > 0.05:
        raise ValueError("Quaternion TF inválido")
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    matrix = np.eye(4)
    matrix[:3, :3] = [[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]]
    matrix[:3, 3] = [tx, ty, tz]
    return matrix


def project_pixels(u, v, depth, k, optical_to_fixed):
    z = np.asarray(depth, dtype=float)
    points = np.column_stack(((np.asarray(u) - k[0, 2]) * z / k[0, 0],
                              (np.asarray(v) - k[1, 2]) * z / k[1, 1], z))
    return points @ optical_to_fixed[:3, :3].T + optical_to_fixed[:3, 3]


_SEATING_FAMILY = frozenset({'cadeira', 'banco', 'banqueta', 'poltrona', 'assento', 'sofa'})


def _edit_distance_at_most_one(a: str, b: str) -> bool:
    if a == b:
        return True
    if abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b)) <= 1
    short, long = (a, b) if len(a) < len(b) else (b, a)
    i = j = diffs = 0
    while i < len(short) and j < len(long):
        if short[i] == long[j]:
            i += 1
            j += 1
        else:
            diffs += 1
            if diffs > 1:
                return False
            j += 1
    return True


def _minor_label_drift(left_key: str, right_key: str) -> bool:
    if not left_key or not right_key:
        return False
    if left_key == right_key:
        return True
    if left_key in _SEATING_FAMILY and right_key in _SEATING_FAMILY:
        return True
    return min(len(left_key), len(right_key)) >= 5 and _edit_distance_at_most_one(left_key, right_key)


def _patch_yaw_sector(patch: dict[str, Any], sectors: int = 6) -> int | None:
    pose = patch.get('capture_pose') or {}
    yaw = pose.get('yaw')
    if not isinstance(yaw, (int, float)) or not math.isfinite(yaw):
        return None
    normalized = (math.remainder(yaw, math.tau) + math.pi) % math.tau
    return int(math.floor(normalized / (math.tau / sectors))) % sectors


def _retain_diverse_patches(patches: list[dict[str, Any]], *, limit: int = 6, anchor_poses=None) -> list[dict[str, Any]]:
    """Keep up to `limit` patches preserving distinct viewing-heading sectors."""
    if len(patches) <= limit:
        return list(patches)
    from nara_object_grounding import rebased_instance, shared_surface_support

    indexed = list(enumerate(patches))
    selected_indices: list[int] = []
    # First keep the newest patch from each observed 60-degree heading sector so
    # repeated front views never evict an oblique backrest patch.
    seen_sectors: set[int] = set()
    for idx, patch in reversed(indexed):
        sector = _patch_yaw_sector(patch)
        if sector is not None and sector not in seen_sectors:
            seen_sectors.add(sector)
            selected_indices.append(idx)
            if len(selected_indices) >= limit:
                break
    # Always ensure the newest patch is kept even if all sectors were full.
    newest_idx = indexed[-1][0]
    if newest_idx not in selected_indices:
        if len(selected_indices) >= limit:
            selected_indices.pop()
        selected_indices.append(newest_idx)
    if len(selected_indices) < limit:
        rebased_cache = {idx: rebased_instance(patch, anchor_poses) for idx, patch in indexed}
        remaining = [idx for idx, _ in indexed if idx not in selected_indices]
        while remaining and len(selected_indices) < limit:
            # Prefer remaining patches with lowest overlap to already-selected
            # patches (most novel surface coverage), breaking ties by recency.
            best_idx = min(
                remaining,
                key=lambda idx: (
                    max((shared_surface_support(rebased_cache[idx], rebased_cache[s])
                         for s in selected_indices), default=0.),
                    -idx,
                ),
            )
            selected_indices.append(best_idx)
            remaining.remove(best_idx)
    selected_indices.sort()
    return [patches[idx] for idx in selected_indices]


def _refined_patch_position(patches: list[dict[str, Any]], anchor_poses=None) -> np.ndarray | None:
    from nara_object_grounding import rebased_instance

    positions = []
    for patch in patches:
        current = rebased_instance(patch, anchor_poses)
        pos = current.get('position')
        if pos is not None and len(pos) == 3 and all(math.isfinite(float(v)) for v in pos):
            positions.append([float(v) for v in pos])
    if not positions:
        return None
    return np.median(np.asarray(positions, dtype=float), axis=0)


class RGBDMap:
    def __init__(self, voxel_m=0.10, max_voxels=60000, stride=8):
        if voxel_m <= 0 or max_voxels <= 0 or stride <= 0:
            raise ValueError("Parâmetros geométricos devem ser positivos")
        self.voxel_m, self.max_voxels, self.stride = voxel_m, max_voxels, stride
        self.lock = threading.RLock()
        self.voxels: OrderedDict = OrderedDict()
        self.objects: list[dict[str, Any]] = []
        self._objects_rev = 0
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
        if _fast_kernels is not None:
            proj = _fast_kernels.rgbd_voxel_project(
                depth,
                rgb,
                k,
                optical_to_fixed,
                stride=self.stride,
                min_depth=0.25,
                max_depth=8.0,
                voxel_m=self.voxel_m,
            )
            if not proj.ok or proj.points_xyzrgb.shape[0] == 0:
                return 0
            keys_list = proj.voxel_keys.tolist()
            values = proj.points_xyzrgb
        else:
            v, u = np.mgrid[0:depth.shape[0]:self.stride, 0:depth.shape[1]:self.stride]
            z = depth[v, u]
            valid = np.isfinite(z) & (z >= 0.25) & (z <= 8.0)
            if not valid.any():
                return 0
            points = project_pixels(u[valid], v[valid], z[valid], k, optical_to_fixed)
            colors = rgb[v[valid], u[valid], :3].astype(float) / 255.0
            keys = np.floor(points / self.voxel_m).astype(np.int64)
            _, indices = np.unique(keys, axis=0, return_index=True)
            # Build rows in one native operation, not thousands of np.r_ dispatches
            # holding the GIL while camera callbacks wait.
            keys_list = keys[indices].tolist()
            values = np.concatenate((points[indices], colors[indices]), axis=1)
        with self.lock:
            if self.frame_id and self.frame_id != frame_id:
                raise ValueError("Não mesclar observações em frames diferentes")
            self.frame_id = frame_id
            voxels = self.voxels
            for key_row, value in zip(keys_list, values):
                key = (key_row[0], key_row[1], key_row[2])
                if key in voxels:
                    value = 0.5 * (voxels[key] + value)
                    voxels.move_to_end(key)
                else:
                    value = value.copy()
                voxels[key] = value
            while len(voxels) > self.max_voxels:
                voxels.popitem(last=False)
            self.frames += 1
            self.version += 1
            self.last_stamp = stamp
        return int(values.shape[0])

    def add_proposals(self, proposals, depth, k, optical_to_fixed, model, frame_id, stamp, *, capture=None,rgb=None,anchor_poses=None,portals=None):
        from nara_object_grounding import (
            category_key,
            instance_patch,
            is_dynamic_label,
            is_inventory_label,
            optical_transform_in_current_map,
            rebased_instance,
        )
        from nara_object_surfaces import ambiguous_chair_fragment, horizontal_patch, is_table_label
        from nara_place_geometry import is_portal_jamb_surface

        added = {}
        h, w = depth.shape
        view = None
        if rgb is not None:
            optical = optical_transform_in_current_map(optical_to_fixed, (capture or {}).get('slam_anchor'), anchor_poses)
            view = (depth, k, optical)
        candidates = [(proposal, str(proposal.get('label', '')).strip()[:80])
                      for proposal in proposals[:32]]
        # Measure tables first so a preceding chair proposal can use the same
        # RGB-D evidence as one that follows the table in the model output.
        table_patches = {
            i: horizontal_patch(depth, k, optical_to_fixed, proposal.get('bbox', []))
            for i, (proposal, label) in enumerate(candidates) if is_table_label(label)
        }
        # Match the bounded visual inventory contract without importing the
        # cognitive layer into geometric/SLAM processes.
        for index, (proposal, label) in enumerate(candidates):
            bbox = proposal.get("bbox", [])
            if (
                proposal.get('dynamic') is True
                or proposal.get('persistent') is False
                or is_dynamic_label(label)
                or not is_inventory_label(label)
                or len(bbox) != 4
            ):
                continue
            try:
                x1, y1, x2, y2 = map(float, bbox)
            except (TypeError, ValueError):
                continue
            if not all(math.isfinite(x) for x in (x1, y1, x2, y2)):
                continue
            if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
                continue
            surface = table_patches.get(index)
            if proposal.get('source')=='vlm_rgbd_surface' and surface is None:continue
            instance=None
            if not surface and rgb is not None:
                prop_mask=proposal.get('mask')
                if prop_mask is None:
                    prop_mask=proposal.get('mask_polygon')
                instance=instance_patch(rgb,depth,k,optical_to_fixed,bbox,capture=capture,mask=prop_mask)
                if instance is None and proposal.get('source') in {'detector','vlm_rgbd_instance','open_vocab_seg'}:continue
            if proposal.get('source')=='vlm_rgbd_instance' and instance is None:continue
            if instance is not None and portals:
                candidate_rebased = rebased_instance(
                    {**instance, 'anchor': (capture or {}).get('slam_anchor')}, anchor_poses
                )
                if is_portal_jamb_surface(candidate_rebased, portals, frame_id=frame_id):
                    continue
            if (instance and proposal.get('source') == 'vlm_rgbd_instance' and category_key(label) == 'cadeira'
                    and any(ambiguous_chair_fragment(instance, table) for table in table_patches.values() if table)):
                continue
            # Região interna reduz contaminação por fundo; não substitui máscara.
            lo_x, hi_x = int((x1 * .8 + x2 * .2) * w), int((x1 * .2 + x2 * .8) * w)
            lo_y, hi_y = int((y1 * .8 + y2 * .2) * h), int((y1 * .2 + y2 * .8) * h)
            if hi_x <= lo_x or hi_y <= lo_y:
                continue
            v, u = np.mgrid[lo_y:hi_y:3, lo_x:hi_x:3]
            z = depth[v, u]
            valid = np.isfinite(z) & (z >= .25) & (z <= 8)
            if valid.sum() < 6 and surface is None and instance is None:
                continue
            spread = float(np.percentile(z[valid], 75) - np.percentile(z[valid], 25)) if valid.any() else None
            if spread is not None and spread > 1.0 and surface is None and instance is None:
                continue
            points = project_pixels(u[valid], v[valid], z[valid], k, optical_to_fixed)
            position = np.asarray(instance['position']) if instance else np.median(surface['points'] if surface else points, axis=0)
            if surface:
                surface.update(stamp_s=stamp,anchor=(capture or {}).get('slam_anchor'))
                surface['capture_pose']={key:(capture or {}).get(key) for key in ('x','y','yaw')}
            if instance:
                instance.update(stamp_s=stamp,anchor=(capture or {}).get('slam_anchor'),
                    capture_pose={key:(capture or {}).get(key) for key in ('x','y','yaw')})
            for attempt in range(4):
                if attempt < 3:
                    with self.lock:
                        if self.frame_id and self.frame_id != frame_id:
                            raise ValueError("Frame semântico incompatível")
                        self.frame_id = frame_id
                        seen_rev = getattr(self, '_objects_rev', 0)
                    # Score O(N) geometry correspondence outside self.lock so telemetry/web
                    # readers never stall behind pairwise point-cloud or ROI checks.
                    match = self.find_correspondence(
                        label, position, surface=surface, instance=instance,
                        anchor_poses=anchor_poses, rgbd_view=view,
                    )
                with self.lock:
                    if self.frame_id and self.frame_id != frame_id:
                        raise ValueError("Frame semântico incompatível")
                    self.frame_id = frame_id
                    if attempt == 3:
                        # Bounded fallback after 3 optimistic retries prevents livelock
                        # under pathological concurrent writers.
                        match = self.find_correspondence(
                            label, position, surface=surface, instance=instance,
                            anchor_poses=anchor_poses, rgbd_view=view,
                        )
                    elif getattr(self, '_objects_rev', 0) != seen_rev:
                        # A concurrent writer mutated self.objects while unlocked;
                        # retry correspondence against the fresh snapshot before inserting.
                        continue
                    if match is not None and match not in self.objects:
                        match = next((o for o in self.objects if o.get('id') == match.get('id')), None)
                    if match:
                        if match.get('stamp')!=stamp:
                            match["observations"] += 1
                        aliases=list(dict.fromkeys(match.get('label_aliases',[match['label']])+[label]))[-8:]
                        match['label_aliases']=aliases
                        match['label_conflict']=len({category_key(value) for value in aliases})>1
                        match["stamp"] = stamp
                        match['sources']=list(dict.fromkeys(match.get('sources',['vlm'])+[proposal.get('source','vlm')]))
                        if proposal.get('score') is not None:match['detector_score']=proposal['score']
                        if surface:
                            evidence=[p for p in match.get('table_surface_evidence',[]) if p.get('stamp_s')!=stamp]
                            match['table_surface_evidence']=(evidence+[surface])[-6:];match['affordance']='table_approach'
                        if instance:
                            evidence=[p for p in match.get('instance_evidence',[]) if p.get('stamp_s')!=stamp]
                            match['instance_evidence']=_retain_diverse_patches(evidence+[instance],limit=6,anchor_poses=anchor_poses)
                            refined=_refined_patch_position(match['instance_evidence'],anchor_poses)
                            if refined is not None:
                                match['x']=round(float(refined[0]),3)
                                match['y']=round(float(refined[1]),3)
                                match['z']=round(float(refined[2]),3)
                                anchor=match.get('slam_anchor')
                                if anchor and match.get('anchor_position') is not None:
                                    if anchor_poses and anchor['id'] in anchor_poses:
                                        old_p=anchor['pose'];new_p=anchor_poses[anchor['id']]
                                        angle=old_p['yaw']-new_p['yaw'];c,s=math.cos(angle),math.sin(angle)
                                        dx,dy=float(refined[0])-new_p['x'],float(refined[1])-new_p['y']
                                        match['anchor_position']={'x':round(old_p['x']+c*dx-s*dy,3),
                                                                  'y':round(old_p['y']+s*dx+c*dy,3)}
                                    else:
                                        match['anchor_position']={'x':match['x'],'y':match['y']}
                        self._objects_rev = getattr(self, '_objects_rev', 0) + 1
                        added[match['id']]=dict(match)
                        break
                    next_id = max(
                        (int(o['id'].split('-')[-1]) for o in self.objects
                         if isinstance(o.get('id'), str) and o['id'].startswith('object-')
                         and o['id'].split('-')[-1].isdigit()),
                        default=0,
                    ) + 1
                    obj = {"id": f"object-{next_id}", "label": label,
                           "x": round(float(position[0]), 3), "y": round(float(position[1]), 3),
                           "z": round(float(position[2]), 3), "frame_id": frame_id,
                           "bbox": [x1, y1, x2, y2], "depth_iqr_m": round(spread, 3) if spread is not None else None,
                           "geometry_status": "rgbd_measured", "semantic_status": "detector_proposal" if proposal.get('source') in {'detector','open_vocab_seg'} else "vlm_proposal",
                           "sources":[proposal.get('source','vlm')],"detector_score":proposal.get('score'),
                           "accessibility": "unknown", "observations": 1, "model": model, "stamp": stamp}
                    if len(self.objects) < 500:
                        if surface:obj.update(table_surface_evidence=[surface],affordance='table_approach',label_aliases=[label])
                        if instance:obj.update(instance_evidence=[instance],label_aliases=[label],
                            geometry_status='rgbd_segmented_surface',extent_status='visible_surface_only')
                        self.objects.append(obj)
                        self._objects_rev = getattr(self, '_objects_rev', 0) + 1
                        added[obj['id']]=dict(obj)
                    break
        with self.lock:
            if added:
                self.version += 1
        return list(added.values())

    def find_correspondence(self,label,position,*,surface=None,instance=None,anchor_poses=None,rgbd_view=None):
        """Associate measured surfaces without letting a visual name define identity.

        Cross-class/representation matches need shared measured 3D points;
        overlapping boxes alone remain insufficient for conflicting labels.
        """
        from nara_object_surfaces import table_points,overlapping_table_surfaces
        from nara_object_grounding import category_key,is_inventory_object,overlapping_instances,rebased_instance,shared_surface_support
        from nara_object_grounding import connected_surfaces
        # Inference may finish after a loop closure. Compare BOTH the frozen
        # new capture and old evidence in the same current optimized frame.
        if instance:instance=rebased_instance(instance,anchor_poses)
        if surface:surface={**surface,'points':table_points({'table_surface_evidence':[surface]},anchor_poses)}
        key = category_key(label)
        # Snapshot current objects under self.lock, then perform all O(N)
        # point-cloud/depth correspondence scoring outside self.lock.
        with self.lock:
            candidates = [
                (
                    obj,
                    dict(obj),
                    list(obj.get('instance_evidence', ())),
                    list(obj.get('table_surface_evidence', ())),
                )
                for obj in self.objects
            ]

        best_ref = None
        best_id = None
        best_score = None
        partial_matches = []
        pos_arr = np.asarray(position, dtype=float)
        for orig_ref, obj, inst_ev, tbl_ev in candidates:
            if not is_inventory_object(obj):
                continue
            old_instances = [rebased_instance(p, anchor_poses) for p in inst_ev]
            old_tables = [{'points': table_points({'table_surface_evidence': [p]}, anchor_poses)} for p in tbl_ev]
            obj_key = category_key(obj['label'])
            same_category = key == obj_key
            table_overlap = bool(surface and any(overlapping_table_surfaces(surface, p) for p in old_tables))
            overlapping = [old for old in old_instances if instance and overlapping_instances(instance, old)]
            # A detector may call the observed tabletop a bench. A measured
            # table plane and the same observed foreground can share identity
            # while keeping that semantic disagreement explicit.
            current = surface or instance
            if current:
                comparable = [*old_tables, *old_instances] if surface else [*old_instances, *old_tables]
                support = max((shared_surface_support(current, prior) for prior in comparable), default=0.)
                if not table_overlap and support < .45 and not (same_category and overlapping):
                    if (instance and rgbd_view is not None
                            and obj.get('stamp') != instance.get('stamp_s')
                            and old_instances):
                        if same_category:
                            partial_matches.append((orig_ref, obj.get('id'), old_instances, .50))
                        elif not tbl_ev:
                            req = .55 if _minor_label_drift(key, obj_key) else .65
                            partial_matches.append((orig_ref, obj.get('id'), old_instances, req))
                    continue
                # A measured match outranks a box-only match, regardless of
                # storage order or which landmark was first seen.
                score = (1.0 + support if table_overlap else support, same_category)
            else:
                distance = float(np.linalg.norm(pos_arr - [obj['x'], obj['y'], obj['z']]))
                if distance >= .6 or obj['label'].casefold() != label.casefold():
                    continue
                score = (-distance, same_category)
            if best_score is None or score > best_score:
                best_ref, best_id, best_score = orig_ref, obj.get('id'), score

        if best_ref is None and partial_matches:
            bridged = [
                (orig_ref, obj_id)
                for orig_ref, obj_id, patches, req_support in partial_matches
                if any(
                    old.get('stamp_s') != instance.get('stamp_s')
                    and connected_surfaces(old, instance, *rgbd_view, min_support=req_support)
                    for old in patches
                )
            ]
            if len(bridged) == 1:
                best_ref, best_id = bridged[0]

        if best_ref is None:
            return None
        with self.lock:
            for live_obj in self.objects:
                if live_obj is best_ref or (best_id is not None and live_obj.get('id') == best_id):
                    if is_inventory_object(live_obj):
                        return live_obj
                    return None
        return None

    def surface_objects(self):
        from nara_object_grounding import is_inventory_object

        with self.lock:
            raw_objects = [
                dict(obj) for obj in self.objects
                if (obj.get('instance_evidence') or obj.get('table_surface_evidence'))
            ]
        return [obj for obj in raw_objects if is_inventory_object(obj)]

    def snapshot(self, limit=12000, *, include_surface_points=True, inventory_only=False):
        from nara_object_grounding import is_inventory_object

        with self.lock:
            version = self.version
            frame_id = self.frame_id
            voxel_m = self.voxel_m
            frames = self.frames
            voxel_count = len(self.voxels)
            stamp = self.last_stamp
            if limit <= 0 or voxel_count == 0:
                sampled = None
            else:
                step = max(1, math.ceil(voxel_count / max(1, limit)))
                if step >= voxel_count:
                    sampled = [next(iter(self.voxels.values()))]
                elif step == 1:
                    sampled = list(self.voxels.values())
                else:
                    sampled = list(itertools.islice(self.voxels.values(), 0, None, step))
            raw_objects = []
            for obj in self.objects:
                copied = dict(obj)
                if 'detector_evidence_views' in copied and isinstance(copied['detector_evidence_views'], list):
                    copied['detector_evidence_views'] = list(copied['detector_evidence_views'])
                raw_objects.append(copied)

        if inventory_only:
            objects = [obj for obj in raw_objects if is_inventory_object(obj)]
        else:
            objects = raw_objects
        if not include_surface_points:
            for obj in objects:
                for field in ('instance_evidence', 'table_surface_evidence'):
                    evidence = obj.get(field)
                    if evidence:
                        obj[field] = [{k: v for k, v in patch.items() if k != 'points'} for patch in evidence]
        points = np.round(np.asarray(sampled), 3).tolist() if sampled else []
        return {"version": version, "frame_id": frame_id, "voxel_m": voxel_m,
                "frames": frames, "voxel_count": voxel_count, "stamp": stamp,
                "points": points,
                "objects": objects,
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
            self._objects_rev = getattr(self, '_objects_rev', 0) + 1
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
