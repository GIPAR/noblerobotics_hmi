"""Visible instance surfaces from a visual box + registered RGB-D, no actuators.

GrabCut separates appearance; measured boundary depth must corroborate a
foreground surface. This cannot prove its semantic class or hidden geometry.
All dimensions are sensor-frame metric checks, not simulator object templates.
"""
import math
import re
import unicodedata

import cv2
import numpy as np

from nara_mapping import project_pixels


_ARTICLES = {'o', 'a', 'os', 'as', 'um', 'uma', 'uns', 'umas', 'an', 'the'}
_NON_OBJECT_NOUNS = {
    'batente', 'batentes', 'caixonete', 'door', 'doors', 'doorway', 'doorways',
    'porta', 'portas', 'vao', 'vaos', 'janela', 'janelas', 'window', 'windows',
    'parede', 'pared', 'paredes', 'wall', 'walls', 'piso', 'pisos', 'chao', 'floor',
    'teto', 'tetos', 'ceiling', 'forro', 'rodape', 'soleira',
    'concreto', 'betao', 'cemento', 'cimento', 'concrete', 'cement',
    'argamassa', 'reboco', 'madeira', 'wood', 'vidro', 'metal', 'plastico',
}
_TRANSIENT_HUMAN_NOUNS = frozenset({
    'person', 'people', 'human', 'humans', 'pedestrian', 'pedestrians',
    'pessoa', 'pessoas', 'humano', 'humanos', 'pedestre', 'pedestres',
    'homem', 'homens', 'mulher', 'mulheres',
})
_HUMAN_POSTURE_PREFIXES = frozenset({'standing', 'walking', 'sitting', 'seated'})
_VISUAL_QUALIFIERS = frozenset({
    'azul', 'azuis', 'vermelho', 'vermelha', 'vermelhos', 'vermelhas',
    'verde', 'verdes', 'preto', 'preta', 'pretos', 'pretas',
    'branco', 'branca', 'brancos', 'brancas', 'cinza', 'cinzas',
    'amarelo', 'amarela', 'amarelos', 'amarelas', 'marrom', 'marrons',
    'rosa', 'roxo', 'roxa', 'bege', 'claro', 'clara', 'escuro', 'escura',
    'grande', 'grandes', 'pequeno', 'pequena', 'pequenos', 'pequenas',
    'livre', 'livres', 'vazio', 'vazia', 'ocupado', 'ocupada',
    'giratoria', 'giratorio', 'dobravel', 'dobraveis', 'estofada', 'estofado',
    'plastica', 'plastico', 'metalica', 'metalico', 'redonda', 'redondo',
    'quadrada', 'quadrado', 'retangular', 'lateral', 'baixa', 'baixo',
    'alta', 'alto', 'escolar', 'executiva', 'executivo', 'ergonomica',
    'ergonomico', 'retratil',
    'blue', 'red', 'green', 'black', 'white', 'gray', 'grey',
    'yellow', 'brown', 'small', 'large', 'wooden', 'plastic', 'metal',
    'round', 'square', 'swivel', 'folding', 'office',
})
_COLLAPSIBLE_FURNITURE_HEADS = frozenset({
    'mesa', 'cadeira', 'banco', 'banqueta', 'poltrona', 'sofa', 'cama',
    'armario', 'estante', 'balcao', 'pia', 'geladeira', 'lixeira',
})
_FURNITURE_PREP_CONNECTORS = frozenset({'de', 'da', 'do', 'das', 'dos', 'com', 'para', 'em'})
_PROTECTED_COMPOUND_KEYS = frozenset({
    'vaso sanitario',
    'controle remoto',
    'placa de pare',
    'escova de dentes',
    'taco de beisebol',
    'luva de beisebol',
    'cadeira de rodas',
    'cadeira de roda',
    'cadeira motorizada',
    'guarda-chuva',
    'micro-ondas',
    'cachorro-quente',
    'porta de vidro',
    'porta de correr',
    'porta automatica',
    'porta de elevador',
    'quadro branco',
    'extintor de incendio',
})
_ENGLISH_COMPOUND_ALIASES = {
    'wheelchair': 'cadeira de rodas',
    'table': 'mesa',
    'coffee table': 'mesa',
    'side table': 'mesa',
    'office chair': 'cadeira',
}
_TRAILING_INDEX_RE = re.compile(r'^#?\d+$')


def _strip_accents(text: str) -> str:
    return ''.join(
        c for c in unicodedata.normalize('NFD', text)
        if unicodedata.category(c) != 'Mn'
    )


def _collapse_furniture_modifiers(tokens: list[str]) -> list[str]:
    if len(tokens) <= 1:
        return tokens
    joined = ' '.join(tokens)
    if joined in _PROTECTED_COMPOUND_KEYS or joined.startswith('cadeira de roda'):
        return tokens
    head = tokens[0]
    if head in _COLLAPSIBLE_FURNITURE_HEADS and len(tokens) >= 2 and tokens[1] in _FURNITURE_PREP_CONNECTORS:
        return [head]
    return tokens


def category_key(label):
    from nara_object_detector import OPEN_VOCAB_PORTUGUESE, PORTUGUESE

    cleaned = re.sub(r'[^\w\s#-]', ' ', str(label or '').casefold(), flags=re.UNICODE)
    normalized_sep = re.sub(r'[-_]+(?=#?\d+\b)', ' ', cleaned).replace('_', ' ')
    normalized_sep = re.sub(r'(?<!\w)-|-(?!\w)', ' ', normalized_sep)
    raw = ' '.join(normalized_sep.split())
    if not raw:
        return ''
    tokens = raw.split()
    while len(tokens) > 1 and tokens[0] in _ARTICLES:
        tokens.pop(0)
    while len(tokens) > 1 and _TRAILING_INDEX_RE.match(tokens[-1]):
        tokens.pop()
    if len(tokens) == 1 and (tokens[0] in _ARTICLES or _TRAILING_INDEX_RE.match(tokens[0])):
        return ''
    candidate = ' '.join(tokens)
    mapped = (
        PORTUGUESE.get(candidate.replace(' ', '_'))
        or _ENGLISH_COMPOUND_ALIASES.get(candidate)
        or OPEN_VOCAB_PORTUGUESE.get(candidate)
        or OPEN_VOCAB_PORTUGUESE.get(candidate.replace(' ', '_'))
    )
    if mapped is None and len(tokens) > 1 and _strip_accents(candidate) not in _PROTECTED_COMPOUND_KEYS:
        trimmed = list(tokens)
        while len(trimmed) > 1 and _strip_accents(trimmed[-1]) in _VISUAL_QUALIFIERS:
            trimmed.pop()
        while len(trimmed) > 1 and _strip_accents(trimmed[0]) in _VISUAL_QUALIFIERS:
            trimmed.pop(0)
        trimmed_phrase = ' '.join(trimmed)
        mapped = (
            PORTUGUESE.get(trimmed_phrase.replace(' ', '_'))
            or _ENGLISH_COMPOUND_ALIASES.get(trimmed_phrase)
            or OPEN_VOCAB_PORTUGUESE.get(trimmed_phrase)
            or OPEN_VOCAB_PORTUGUESE.get(trimmed_phrase.replace(' ', '_'))
            or trimmed_phrase
        )
    value = _strip_accents(mapped if mapped is not None else candidate)
    out_tokens = value.split()
    while len(out_tokens) > 1 and _TRAILING_INDEX_RE.match(out_tokens[-1]):
        out_tokens.pop()
    if ' '.join(out_tokens) not in _PROTECTED_COMPOUND_KEYS:
        while len(out_tokens) > 1 and out_tokens[-1] in _VISUAL_QUALIFIERS:
            out_tokens.pop()
        out_tokens = _collapse_furniture_modifiers(out_tokens)
        while len(out_tokens) > 1 and out_tokens[-1] in _VISUAL_QUALIFIERS:
            out_tokens.pop()
    return ' '.join(out_tokens)


def is_dynamic_label(label) -> bool:
    """True for transient/moving human detections that must never become static furniture."""
    key = category_key(label)
    if not key:
        return False
    parts = [tok for tok in key.split() if tok not in _HUMAN_POSTURE_PREFIXES]
    if not parts:
        return False
    joined = ' '.join(parts)
    return joined in _TRANSIENT_HUMAN_NOUNS or parts[0] in _TRANSIENT_HUMAN_NOUNS


def mark_proposal_persistence(proposal: dict) -> dict:
    """Annotate transient human detections with dynamic=True, persistent=False."""
    if not isinstance(proposal, dict):
        return proposal
    if (
        proposal.get('dynamic') is True
        or proposal.get('persistent') is False
        or is_dynamic_label(proposal.get('label', ''))
    ):
        return {**proposal, 'dynamic': True, 'persistent': False}
    return proposal


def is_inventory_label(label):
    """A material, fixed surface, or transient person never creates static furniture."""
    cleaned = ' '.join(str(label or '').strip().replace('_', ' ').split())
    if not cleaned:
        return False
    noun, _, rest = cleaned.partition(' ')
    if noun.casefold() in _ARTICLES and rest:
        cleaned = rest
    if is_dynamic_label(cleaned):
        return False
    key = category_key(cleaned)
    if not key:
        return False
    head = key.split()[0]
    return key not in _ARTICLES and key not in _NON_OBJECT_NOUNS and head not in _NON_OBJECT_NOUNS


def is_inventory_object(obj):
    if not isinstance(obj, dict):
        return False
    if (
        obj.get('dynamic') is True
        or obj.get('persistent') is False
        or is_dynamic_label(obj.get('label', ''))
    ):
        return False
    return obj.get('semantic_status') == 'human_confirmed' or is_inventory_label(obj.get('label', ''))


def box_coverage(subject, other):
    """Fraction of the subject's ordered image box covered by another box."""
    left, top, right, bottom = subject
    if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
        return 0.
    width = max(0., min(right, other[2]) - max(left, other[0]))
    height = max(0., min(bottom, other[3]) - max(top, other[1]))
    return width * height / ((right - left) * (bottom - top))


def _boundary_support(foreground,depth):
    """Compare the surface with finite adjacent returns, not image color.

    Foreground localization retains its 8m range. A finite background return
    outside that mapping range can corroborate separation without becoming a
    mapped object. Missing/infinite returns are never positive support.
    """
    kernel=np.ones((5,5),np.uint8)
    ring=cv2.dilate(foreground.astype(np.uint8),kernel).astype(bool)&~foreground&np.isfinite(depth)&(depth>=.25)
    if not foreground.any() or not ring.any():return 0.
    adjacent=cv2.dilate(np.where(foreground,depth,-1e4).astype(np.float32),kernel)
    separation=max(.04,.01*float(np.median(depth[foreground])))
    return float(np.mean(depth[ring]-adjacent[ring]>separation))


def _depth_foreground(depth,eligible,inside):
    """Bounded alternative when GrabCut has no depth-supported foreground.

    Use a connected near-depth surface covering most admissible pixels inside
    the proposed box. Two competing surfaces do not establish one instance.
    The caller still checks depth boundaries, extent, self masking and class.
    """
    seeds=eligible&inside
    if seeds.sum()<16:return None
    near=float(np.percentile(depth[seeds],20))
    mask=eligible&(np.abs(depth-near)<max(.10,.025*near))
    count,labels,_,_=cv2.connectedComponentsWithStats(mask.astype(np.uint8),8)
    candidates=[]
    for component in range(1,count):
        foreground=labels==component;overlap=int(np.sum(foreground&seeds))
        if overlap<16 or overlap<.5*int(seeds.sum()):continue
        support=_boundary_support(foreground,depth)
        if support>=.25:candidates.append((support,overlap,foreground))
    return max(candidates,key=lambda item:item[:2])[2] if candidates else None


def _coherent_foreground(mask, depth):
    """Keep a dominant foreground component separated by measured depth edges."""
    height, width = mask.shape
    # Interleave pixels and their horizontal/vertical links so neighbouring
    # foreground pixels only connect across a small measured depth step.
    links = np.zeros((2 * height - 1, 2 * width - 1), np.uint8)
    links[::2, ::2] = mask
    measured = np.where(mask, depth, 0.)
    links[::2, 1::2] = mask[:, :-1] & mask[:, 1:] & (np.abs(np.diff(measured, axis=1)) <= .08)
    links[1::2, ::2] = mask[:-1] & mask[1:] & (np.abs(np.diff(measured, axis=0)) <= .08)
    _, labels = cv2.connectedComponents(links, connectivity=4)
    labels = labels[::2, ::2]
    counts = np.bincount(labels[mask])
    if not len(counts):
        return None
    main = counts.argmax()
    if counts[main] < max(16, .8 * counts.sum()):
        return None
    return labels == main


def _boundary_support_in_depth(foreground, full_depth, y0, y1, x0, x1, halo=6):
    """Evaluate boundary separation in a wider full-image halo without crop truncation."""
    h, w = full_depth.shape
    hy0, hy1 = max(0, y0 - halo), min(h, y1 + halo)
    hx0, hx1 = max(0, x0 - halo), min(w, x1 + halo)
    padded = np.zeros((hy1 - hy0, hx1 - hx0), bool)
    padded[y0 - hy0:y1 - hy0, x0 - hx0:x1 - hx0] = foreground
    return _boundary_support(padded, full_depth[hy0:hy1, hx0:hx1])


def _vertical_wall_continuation(foreground, full_depth, k, y0, y1, x0, x1):
    """Detect wall/door-jamb vertical reveals continuing outside the crop in full depth.

    Purely sensor-frame geometric check: rejects strips whose measured surface
    extends >0.40 m vertically outside the segmented patch while lacking
    far-background separation on both horizontal sides (one-sided wall cliff).
    """
    ys, xs = np.where(foreground)
    if len(ys) < 16:
        return False
    h, w = full_depth.shape
    fy = float(k[1, 1])
    fg_cols = np.unique(xs)
    up_spans, down_spans, total_spans = [], [], []
    for cx in fg_cols:
        col_ys = ys[xs == cx]
        gy_top = y0 + int(col_ys.min())
        gy_bot = y0 + int(col_ys.max())
        gx = x0 + int(cx)
        z_top = float(full_depth[gy_top, gx])
        z_bot = float(full_depth[gy_bot, gx])
        if not (math.isfinite(z_top) and math.isfinite(z_bot)):
            continue
        tol_top = max(.06, .02 * z_top)
        tol_bot = max(.06, .02 * z_bot)
        up = 0
        cur_z = z_top
        for ry in range(gy_top - 1, -1, -1):
            dz = float(full_depth[ry, gx])
            if not math.isfinite(dz) or dz < .25 or abs(dz - z_top) > tol_top or abs(dz - cur_z) > max(.04, .015 * cur_z):
                break
            cur_z = dz
            up += 1
        down = 0
        cur_z = z_bot
        for ry in range(gy_bot + 1, h):
            dz = float(full_depth[ry, gx])
            if not math.isfinite(dz) or dz < .25 or abs(dz - z_bot) > tol_bot or abs(dz - cur_z) > max(.04, .015 * cur_z):
                break
            cur_z = dz
            down += 1
        up_m = up * z_top / fy
        down_m = down * z_bot / fy
        up_spans.append(up_m)
        down_spans.append(down_m)
        total_spans.append(up_m + down_m)
    if not total_spans:
        return False
    totals = np.asarray(total_spans, dtype=float)
    median_total = float(np.median(totals))
    frac_over_40 = float(np.mean(totals > .40))
    if median_total <= .40 or frac_over_40 < .50:
        return False
    # Check both horizontal sides in the full depth image: a wall reveal or
    # door jamb has a wall/closer face on one side and drops to far background
    # on at most one side.
    fg_z = float(np.median(full_depth[y0 + ys, x0 + xs]))
    sep = max(.04, .01 * fg_z)
    rows_u = np.unique(ys)
    left_far = right_far = 0
    for ry in rows_u:
        row_xs = xs[ys == ry]
        lx = x0 + int(row_xs.min())
        rx = x0 + int(row_xs.max())
        gy = y0 + int(ry)
        lz = float(full_depth[gy, lx])
        rz = float(full_depth[gy, rx])
        if lx >= 2:
            nl = full_depth[gy, max(0, lx - 6):lx]
            nl = nl[np.isfinite(nl) & (nl >= .25)]
            if len(nl) and float(np.median(nl)) > lz + sep:
                left_far += 1
        if rx + 2 < w:
            nr = full_depth[gy, rx + 1:min(w, rx + 7)]
            nr = nr[np.isfinite(nr) & (nr >= .25)]
            if len(nr) and float(np.median(nr)) > rz + sep:
                right_far += 1
    n_rows = max(1, len(rows_u))
    one_sided = min(left_far / n_rows, right_far / n_rows) < .25
    if one_sided:
        return True
    return (median_total > .80 and frac_over_40 >= .70
            and float(np.median(up_spans)) > .30 and float(np.median(down_spans)) > .30)


def instance_patch(rgb,depth,k,transform,bbox,*,capture=None,portals=None,mask=None):
    try:
        l,t,r,b=map(float,bbox)
        if not (0<=l<r<=1 and 0<=t<b<=1):return None
        if rgb.shape[:2]!=depth.shape or rgb.dtype!=np.uint8 or k.shape!=(3,3) or transform.shape!=(4,4):return None
        if not np.isfinite(k).all() or not np.isfinite(transform).all() or min(k[0,0],k[1,1])<=0:return None
        h,w=depth.shape
        pad=max(4,min(16,int(min((r-l)*w,(b-t)*h)*.2)))
        x0=max(0,int(l*w)-pad);y0=max(0,int(t*h)-pad)
        x1=min(w,int(r*w)+pad);y1=min(h,int(b*h)+pad)
        image=rgb[y0:y1,x0:x1].copy()
        if min(image.shape[:2])<8:return None
        # Bound segmentation work for high-resolution cameras. Projection still
        # uses the original calibration and original registered depth pixels.
        scale=min(1.,192./max(image.shape[:2]))
        small=cv2.resize(image,None,fx=scale,fy=scale) if scale<1 else image
        rect=(int((l*w-x0)*scale),int((t*h-y0)*scale),
              max(1,int((r-l)*w*scale)),max(1,int((b-t)*h*scale)))
        v,u = np.mgrid[y0:y1,x0:x1]
        z = depth[y0:y1,x0:x1]
        valid = np.isfinite(z) & (z >= .25) & (z <= 8.)
        points = project_pixels(u.ravel(), v.ravel(), np.where(valid,z,0).ravel(), k, transform).reshape(*z.shape,3)
        eligible = valid & (points[:,:,2] > .08) & (points[:,:,2] < 6.)
        if eligible.sum() < 16:
            return None
        inside = (u >= l*w) & (u < r*w) & (v >= t*h) & (v < b*h)

        def measured_patch(foreground, method):
            coherent = _coherent_foreground(foreground, z)
            if coherent is None:
                return None
            support = _boundary_support_in_depth(coherent, depth, y0, y1, x0, x1)
            cloud = points[coherent]
            if len(cloud) < 16 or support < .25:
                return None
            if _vertical_wall_continuation(coherent, depth, k, y0, y1, x0, x1):
                return None
            low,high = np.percentile(cloud,[5,95],axis=0)
            if np.sort(high-low)[-2] < .025 or max(high-low) > 4.:
                return None
            if capture and all(capture.get(key) is not None for key in ('x','y','yaw')):
                from nara_safety import FOOTPRINT
                c,s = math.cos(capture['yaw']),math.sin(capture['yaw'])
                local = (cloud[:,:2]-[capture['x'],capture['y']]) @ np.array([[c,-s],[s,c]])
                xmin,xmax,ymin,ymax = FOOTPRINT
                own = (local[:,0]>=xmin)&(local[:,0]<=xmax)&(local[:,1]>=ymin)&(local[:,1]<=ymax)
                if np.mean(own) > .5:
                    return None
            sampled = cloud[::max(1,math.ceil(len(cloud)/180))]
            result = {'points':np.round(sampled,4).tolist(),
                    'position':np.round(np.median(cloud,axis=0),4).tolist(),
                    'bounds_3d':np.round([low,high],4).tolist(),'pixel_support':int(len(cloud)),
                    'boundary_depth_support':round(support,3),'source':'registered_rgbd_foreground_segment',
                    'segmentation_method':method,'extent_status':'visible_surface_only',
                    'semantic_class_verified':False}
            if portals:
                from nara_place_geometry import is_portal_jamb_surface
                if is_portal_jamb_surface(result, portals, frame_id=(capture or {}).get('frame_id')):
                    return None
            return result

        # Mask-aware 3D grounding: when an instance segmentation mask (binary or
        # polygon) is supplied, extract 3D points strictly inside the object mask
        # instead of bounding-box background corners, while preserving all metric
        # boundary, wall-continuation, extent, self-footprint, and portal checks.
        if mask is not None:
            from nara_open_vocab_perception import resolve_binary_mask

            full_seg = resolve_binary_mask(mask, h, w)
            if full_seg is not None:
                seg_crop = full_seg[y0:y1, x0:x1] & eligible
                if int(seg_crop.sum()) >= 16:
                    masked_patch = measured_patch(seg_crop, 'open_vocab_seg_mask')
                    if masked_patch is not None:
                        return masked_patch
                    med_z = float(np.median(z[seg_crop]))
                    trimmed_seg = seg_crop & (np.abs(z - med_z) <= max(.16, .05 * med_z))
                    if int(trimmed_seg.sum()) >= 16:
                        masked_patch = measured_patch(trimmed_seg, 'open_vocab_seg_mask')
                        if masked_patch is not None:
                            return masked_patch
                return None

        # Fast deterministic depth-connected-component segmentation around
        # object depth: zero global RNG mutation and zero multi-seed GrabCut loop.
        seeds = eligible & inside
        seed_total = int(seeds.sum())
        if seed_total >= 16:
            ch, cw = z.shape
            links = np.zeros((2 * ch - 1, 2 * cw - 1), np.uint8)
            links[::2, ::2] = eligible
            measured_z = np.where(eligible, z, 0.)
            links[::2, 1::2] = eligible[:, :-1] & eligible[:, 1:] & (np.abs(np.diff(measured_z, axis=1)) <= .08)
            links[1::2, ::2] = eligible[:-1, :] & eligible[1:, :] & (np.abs(np.diff(measured_z, axis=0)) <= .08)
            comp_count, comp_labels = cv2.connectedComponents(links, connectivity=4)
            comp_labels = comp_labels[::2, ::2]
            min_in_box = max(16, int(.15 * seed_total))
            valid_depth_patches = []
            for cid in range(1, comp_count):
                comp = comp_labels == cid
                comp_in = comp & inside
                in_count = int(comp_in.sum())
                if in_count < min_in_box:
                    continue
                comp_total = int(comp.sum())
                if in_count < .5 * comp_total:
                    continue
                patch = None
                if in_count >= .75 * comp_total:
                    patch = measured_patch(comp, 'depth_connected_foreground')
                if patch is None:
                    patch = measured_patch(comp_in, 'depth_connected_foreground')
                if patch is not None:
                    valid_depth_patches.append((in_count, patch['boundary_depth_support'], patch))
            if not valid_depth_patches:
                alternative = _depth_foreground(z, eligible, inside)
                if alternative is not None:
                    alt_patch = measured_patch(alternative, 'depth_connected_foreground')
                    if alt_patch is not None:
                        return alt_patch
            elif len(valid_depth_patches) == 1:
                return valid_depth_patches[0][2]
            else:
                valid_depth_patches.sort(key=lambda item: (item[0], item[1]), reverse=True)
                if valid_depth_patches[0][0] >= 3 * valid_depth_patches[1][0] and valid_depth_patches[0][0] >= .5 * seed_total:
                    return valid_depth_patches[0][2]
                # Two competing unconnected depth surfaces inside one box do not
                # establish a single object instance.
                return None

        # Degenerate depth mask fallback: at most ONE bounded GrabCut pass
        # (never mutating OpenCV's process-global RNG state).
        if float(np.ptp(z[eligible])) <= .04:
            return None
        sh, sw = small.shape[:2]
        if sh < 4 or sw < 4:
            return None
        rx = max(1, min(sw - 2, rect[0]))
        ry = max(1, min(sh - 2, rect[1]))
        rw = max(1, min(sw - 1 - rx, rect[2]))
        rh = max(1, min(sh - 1 - ry, rect[3]))
        clamped_rect = (rx, ry, rw, rh)
        mask = np.zeros((sh, sw), np.uint8)
        cv2.grabCut(small, mask, clamped_rect, np.zeros((1, 65)), np.zeros((1, 65)), 2, cv2.GC_INIT_WITH_RECT)
        foreground = ((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)).astype(np.uint8)
        foreground = cv2.resize(
            foreground,
            (image.shape[1], image.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        ).astype(bool) & eligible
        if foreground.sum() < 16:
            return None
        support = _boundary_support_in_depth(foreground, depth, y0, y1, x0, x1)
        if support < .25:
            return None
        return measured_patch(foreground, 'grabcut_rgbd')
    except (ValueError,TypeError,IndexError,KeyError,cv2.error):return None


def overlapping_instances(left,right):
    """Partial visible bounds can correspond despite an occluded centroid."""
    try:
        a=np.asarray(left['bounds_3d'],float);b=np.asarray(right['bounds_3d'],float)
        if a.shape!=(2,3) or b.shape!=(2,3) or not np.isfinite([a,b]).all():return False
        if np.any(a[1]<a[0]) or np.any(b[1]<b[0]):return False
        # Sensor/partial-view margin, never collision inflation or free space.
        a=a+np.array([[-.05]*3,[.05]*3]);b=b+np.array([[-.05]*3,[.05]*3])
        intersection=np.maximum(0,np.minimum(a[1],b[1])-np.maximum(a[0],b[0]))
        # An occluded view can expose a narrow leg while another exposes the
        # seat. Compare support on EVERY axis; a volume ratio alone penalizes
        # these complementary partial views and fragments one identity.
        return bool(np.all(intersection/np.minimum(a[1]-a[0],b[1]-b[0])>=.5))
    except (KeyError,ValueError,TypeError,ZeroDivisionError):return False


def shared_surface_support(left,right,tolerance_m=.08):
    """Measured point agreement, including a partial view of the same surface.

    This supports identity, not a semantic class or an inferred hidden volume.
    Bound the pairwise work; proximity of bounding boxes alone scores zero.
    """
    try:
        a=np.asarray(left['points'],float);b=np.asarray(right['points'],float)
        if any(p.ndim!=2 or p.shape[1]!=3 or len(p)<12 or not np.isfinite(p).all() for p in (a,b)):return 0.
        a=a[::max(1,math.ceil(len(a)/400))];b=b[::max(1,math.ceil(len(b)/400))]
        if np.any(a.min(0)>b.max(0)+tolerance_m) or np.any(b.min(0)>a.max(0)+tolerance_m):return 0.
        distance=np.sum((a[:,None,:]-b[None,:,:])**2,axis=2)
        return max(float(np.mean(distance.min(0)<=tolerance_m**2)),float(np.mean(distance.min(1)<=tolerance_m**2)))
    except (KeyError,ValueError,TypeError):return 0.


def optical_transform_in_current_map(transform, anchor, poses):
    if not anchor or not poses or anchor['id'] not in poses:
        return transform
    old, new = anchor['pose'], poses[anchor['id']]
    angle = new['yaw'] - old['yaw']
    c, s = math.cos(angle), math.sin(angle)
    rotation = np.array([[c, -s], [s, c]])
    updated = transform.copy()
    updated[:2, :3] = rotation @ transform[:2, :3]
    updated[:2, 3] = rotation @ (transform[:2, 3] - [old['x'], old['y']]) + [new['x'], new['y']]
    return updated


def connected_surfaces(left, right, depth, k, transform, *, min_support=.50):
    """Require one current depth component to meet both partial observations.

    Symmetric in (left, right), resolution-independent via bounded ROI stride,
    range-scaled for oblique views, and normalized over in-FOV samples.
    """
    points = [np.asarray(patch.get('points', []), dtype=float) for patch in (left, right)]
    if any(p.ndim != 2 or p.shape[1] != 3 or len(p) < 16 or not np.isfinite(p).all() for p in points):
        return False
    # Measure only nearby, complementary fragments. A link through the floor
    # or the rest of the scene cannot join them outside this bounded volume.
    gap = np.maximum(points[0].min(0) - points[1].max(0), points[1].min(0) - points[0].max(0))
    if np.linalg.norm(np.maximum(0, gap)) > .20:
        return False
    lower = np.minimum(points[0].min(0), points[1].min(0)) - .035
    upper = np.maximum(points[0].max(0), points[1].max(0)) + .035
    if lower[2] < .08 or np.max(upper - lower) > 1.6:
        return False

    def project_valid(cloud):
        optical = (cloud - transform[:3, 3]) @ transform[:3, :3]
        in_front = np.isfinite(optical).all(axis=1) & (optical[:, 2] >= .25)
        if not in_front.any():
            return None, in_front
        uv = optical[in_front, :2] / optical[in_front, 2, None] * [k[0, 0], k[1, 1]] + k[:2, 2]
        return uv, in_front

    bounds = np.stack(np.meshgrid(*zip(lower, upper), indexing='ij'), axis=-1).reshape(-1, 3)
    outline, outline_ok = project_valid(bounds)
    if outline is None or not outline_ok.all():
        combined = np.vstack(points)
        outline, _ = project_valid(combined)
        if outline is None or len(outline) < 12 or not np.isfinite(outline).all():
            return False
    height, width = depth.shape
    x0, y0 = np.maximum(0, np.floor(outline.min(0)).astype(int))
    x1, y1 = np.minimum([width, height], np.ceil(outline.max(0)).astype(int) + 1)
    if x1 <= x0 or y1 <= y0:
        return False
    # Downsample large close-range or high-resolution ROIs (e.g. 1280x720 ZED)
    # rather than failing at a fixed pixel ceiling.
    stride = max(1, math.ceil(max(x1 - x0, y1 - y0) / 240))
    v, u = np.mgrid[y0:y1:stride, x0:x1:stride]
    z = depth[v, u]
    valid = np.isfinite(z) & (z >= .25) & (z <= 8.)
    cloud = project_pixels(u.ravel(), v.ravel(), np.where(valid, z, 0.).ravel(), k, transform)
    cloud = cloud.reshape(*z.shape, 3)
    in_volume = valid & np.all((cloud >= lower) & (cloud <= upper), axis=2)
    if not in_volume.any():
        return False
    median_z = float(np.median(z[in_volume]))
    # Scale 3D adjacency step with range and stride while capping below the
    # cut-band separation so disconnected neighboring furniture never merges.
    step_m = min(.08, max(.035, .012 * median_z * stride))
    links = np.zeros((2 * z.shape[0] - 1, 2 * z.shape[1] - 1), np.uint8)
    links[::2, ::2] = in_volume
    links[::2, 1::2] = (in_volume[:, :-1] & in_volume[:, 1:]
                       & (np.linalg.norm(np.diff(cloud, axis=1), axis=2) <= step_m))
    links[1::2, ::2] = (in_volume[:-1, :] & in_volume[1:, :]
                       & (np.linalg.norm(np.diff(cloud, axis=0), axis=2) <= step_m))
    count, labels = cv2.connectedComponents(links, connectivity=4)
    labels = labels[::2, ::2]
    search_r = max(4, min(8, math.ceil(6 / stride)))
    rows, cols = np.mgrid[-search_r:search_r + 1, -search_r:search_r + 1]

    def support(samples):
        uv, in_front = project_valid(samples)
        if uv is None:
            return np.zeros(count)
        visible_samples = samples[in_front]
        in_fov = (uv[:, 0] >= x0) & (uv[:, 0] < x1) & (uv[:, 1] >= y0) & (uv[:, 1] < y1)
        if int(np.sum(in_fov)) < 12:
            return np.zeros(count)
        uv = uv[in_fov]
        visible_samples = visible_samples[in_fov]
        cx = np.rint((uv[:, 0] - x0) / stride).astype(int)
        cy = np.rint((uv[:, 1] - y0) / stride).astype(int)
        sy = np.clip(cy[:, None] + rows.ravel(), 0, z.shape[0] - 1)
        sx = np.clip(cx[:, None] + cols.ravel(), 0, z.shape[1] - 1)
        distance = np.linalg.norm(cloud[sy, sx] - visible_samples[:, None, :], axis=2)
        distance[labels[sy, sx] == 0] = np.inf
        nearest = distance.argmin(axis=1)
        sample_index = np.arange(len(visible_samples))
        close = distance[sample_index, nearest] <= step_m
        evidence = labels[sy[sample_index, nearest], sx[sample_index, nearest]]
        return np.bincount(evidence[close], minlength=count) / len(visible_samples)

    return bool(np.any(np.minimum(support(points[0]), support(points[1]))[1:] >= min_support))


def rebased_instance(patch,poses=None):
    """Read a captured patch in the current SLAM frame; never mutate evidence."""
    anchor=patch.get('anchor')
    if not anchor or not poses or anchor['id'] not in poses:return patch
    old=anchor['pose'];new=poses[anchor['id']];angle=new['yaw']-old['yaw'];c,s=math.cos(angle),math.sin(angle)
    def transform(points):
        result=np.asarray(points,float).copy()
        result[:,:2]=(result[:,:2]-[old['x'],old['y']])@np.array([[c,s],[-s,c]])+[new['x'],new['y']]
        return result
    low,high=np.asarray(patch['bounds_3d'],float)
    corners=np.array([[x,y,z] for x in (low[0],high[0]) for y in (low[1],high[1]) for z in (low[2],high[2])])
    corners=transform(corners)
    return {**patch,'points':transform(patch['points']).tolist(),
        'position':transform([patch['position']])[0].tolist(),
        'bounds_3d':[corners.min(0).tolist(),corners.max(0).tolist()]}
