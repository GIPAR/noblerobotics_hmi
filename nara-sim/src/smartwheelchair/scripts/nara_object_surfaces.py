"""Measured furniture surfaces, independent of scene names and world files.

Object labels select which affordance to measure; a label never supplies geometry.
"""
import math,re,unicodedata
import cv2
import numpy as np
from nara_mapping import project_pixels


def is_table_label(label):
    value=''.join(c for c in unicodedata.normalize('NFD',str(label).casefold()) if unicodedata.category(c)!='Mn')
    return bool(re.match(r'^(mesa|bancada|table|desk|dining table)\b',value))


def _morton_order(ix, iy):
    """Interleave 16-bit grid coordinates into a 2D space-filling Z-order key."""
    x = np.asarray(ix, dtype=np.uint64) & np.uint64(0xFFFF)
    y = np.asarray(iy, dtype=np.uint64) & np.uint64(0xFFFF)
    for shift, mask in (
        (8, np.uint64(0x00FF00FF)),
        (4, np.uint64(0x0F0F0F0F)),
        (2, np.uint64(0x33333333)),
        (1, np.uint64(0x55555555)),
    ):
        x = (x | (x << np.uint64(shift))) & mask
        y = (y | (y << np.uint64(shift))) & mask
    return x | (y << np.uint64(1))


def _voxel_average_xy(cloud, cell_size=.03):
    """Collapse points into uniform 2D XY voxel cell centroids."""
    pts = np.asarray(cloud, dtype=float)
    if len(pts) <= 1:
        return pts, np.zeros((len(pts), 2), dtype=np.int64)
    origin = pts[:, :2].min(axis=0)
    keys = np.floor((pts[:, :2] - origin) / cell_size).astype(np.int64)
    unique_keys, inverse, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    sums = np.zeros((len(counts), pts.shape[1]), dtype=float)
    np.add.at(sums, inverse, pts)
    return sums / counts[:, None], unique_keys


def spatial_downsample_xy(cloud, *, cell_size=.03, max_points=400):
    """Uniform 2D XY voxel downsampling that preserves outer hull and removes density skew."""
    sampled, unique_keys = _voxel_average_xy(cloud, cell_size=cell_size)
    return _cap_voxel_points(sampled, unique_keys, max_points=max_points)


def _cap_voxel_points(sampled, unique_keys, *, max_points=400):
    if max_points is None or len(sampled) <= max_points:
        return sampled
    hull_indices = np.array([], dtype=int)
    if len(sampled) >= 3:
        try:
            hull = cv2.convexHull(
                np.ascontiguousarray(sampled[:, :2], dtype=np.float32),
                returnPoints=False,
            )
            if hull is not None and len(hull):
                hull_indices = np.unique(hull.ravel().astype(int))
        except cv2.error:
            hull_indices = np.array([], dtype=int)
    if len(hull_indices) >= max_points:
        pick = np.linspace(0, len(hull_indices) - 1, max_points, dtype=int)
        return sampled[hull_indices[pick]]
    mask = np.ones(len(sampled), dtype=bool)
    mask[hull_indices] = False
    rest_indices = np.flatnonzero(mask)
    order = np.argsort(
        _morton_order(unique_keys[rest_indices, 0], unique_keys[rest_indices, 1]),
        kind='mergesort',
    )
    ordered_rest = rest_indices[order]
    budget = max_points - len(hull_indices)
    pick = np.linspace(0, len(ordered_rest) - 1, budget, dtype=int)
    selected = np.concatenate([hull_indices, ordered_rest[pick]])
    selected.sort()
    return sampled[selected]


def _recover_tabletop_border(core_interior, points, valid, depth_grid, height):
    """Recover the 1-strided-pixel (3 px) tabletop border eroded by the 6 px normal stencil.

    Only valid depth pixels within 2.5 cm vertically of the measured plane height
    and 3D-continuous with an 8-connected core tabletop pixel are included, so
    distant coplanar background walls across a depth jump cannot attach.
    """
    core_mask = np.zeros(depth_grid.shape, dtype=bool)
    core_mask[1:-1, 1:-1] = core_interior
    dilated = cv2.dilate(core_mask.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1).astype(bool)
    ring = dilated & ~core_mask & valid & (np.abs(points[:, :, 2] - height) < .025)
    if not ring.any():
        return core_mask
    recovered = np.zeros_like(ring)
    gh, gw = depth_grid.shape
    max_step = np.maximum(.18, .08 * depth_grid)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            r0, r1 = max(0, -dy), gh - max(0, dy)
            c0, c1 = max(0, -dx), gw - max(0, dx)
            nr0, nr1 = max(0, dy), gh - max(0, -dy)
            nc0, nc1 = max(0, dx), gw - max(0, -dx)
            cand_ring = ring[r0:r1, c0:c1] & core_mask[nr0:nr1, nc0:nc1]
            if not cand_ring.any():
                continue
            dist = np.linalg.norm(points[r0:r1, c0:c1] - points[nr0:nr1, nc0:nc1], axis=2)
            recovered[r0:r1, c0:c1] |= cand_ring & (dist <= max_step[r0:r1, c0:c1])
    return core_mask | recovered


def horizontal_patch(depth,k,transform,bbox,*,min_points=30):
    """Extract an observed near-horizontal tabletop, excluding floor/background.

    Depth and transform are from the same capture. The fixed frame's Z axis must
    be gravity aligned. Height/size gates describe a seated-table interaction,
    not an object inventory or an assumption about a specific room.
    """
    try:
        l,t,r,b=map(float,bbox)
        if not (0<=l<r<=1 and 0<=t<b<=1):return None
        h,w=depth.shape;v,u=np.mgrid[0:h:3,0:w:3]
        z=depth[v,u];valid=np.isfinite(z)&(z>=.25)&(z<=8.)
        if min(z.shape)<3 or valid.sum()<min_points:return None
        points=project_pixels(u.ravel(),v.ravel(),np.where(valid,z,0).ravel(),k,transform).reshape(*z.shape,3)
        a=points[1:-1,2:]-points[1:-1,:-2];c=points[2:,1:-1]-points[:-2,1:-1]
        normal=np.cross(a,c);norm=np.linalg.norm(normal,axis=2)
        support=(valid[1:-1,1:-1]&valid[1:-1,2:]&valid[1:-1,:-2]&valid[2:,1:-1]&valid[:-2,1:-1])
        support&=(norm>1e-7)&(np.abs(normal[:,:,2])>.92*norm)
        interior=points[1:-1,1:-1]
        seed=(u[1:-1,1:-1]>=l*w)&(u[1:-1,1:-1]<r*w)&(v[1:-1,1:-1]>=t*h)&(v[1:-1,1:-1]<b*h)
        support&=(interior[:,:,2]>=.6)&(interior[:,:,2]<=1.05)
        cloud=interior[support&seed]
        if len(cloud)<min_points:return None
        bins=np.floor(cloud[:,2]/.025).astype(int);values,counts=np.unique(bins,return_counts=True)
        height=float(np.median(cloud[bins==values[np.argmax(counts)],2]))
        # The visual box is a seed, not the object's metric boundary. Grow only
        # over connected, actually measured horizontal pixels at this height.
        # Disconnected nearby coplanar furniture and hidden surfaces stay out.
        plane=support&(np.abs(interior[:,:,2]-height)<.035)
        _,components=cv2.connectedComponents(plane.astype(np.uint8),8)
        ids,counts=np.unique(components[plane&seed],return_counts=True)
        if not len(ids):return None
        component=int(ids[np.argmax(counts)])
        core_interior=(components==component)&plane
        surface_mask=_recover_tabletop_border(core_interior,points,valid,z,height)
        cloud=points[surface_mask]
        if len(cloud)<min_points:return None
        voxel_cloud,voxel_keys=_voxel_average_xy(cloud,cell_size=.03)
        if len(voxel_cloud)<3:return None
        eigenvalues,axes=np.linalg.eigh(np.cov(voxel_cloud[:,:2].T))
        local=(voxel_cloud[:,:2]-np.mean(voxel_cloud[:,:2],axis=0))@axes
        extent=np.ptp(local,axis=0)
        if np.any(extent<.35) or np.any(extent>4.):return None
        cloud=_cap_voxel_points(voxel_cloud,voxel_keys,max_points=400)
        return {'points':np.round(cloud,4).tolist(),'height_m':round(height,3),'source':'registered_rgbd_horizontal_plane'}
    except (TypeError,ValueError,IndexError,np.linalg.LinAlgError):return None


def table_points(obj,poses=None):
    points=[]
    for patch in obj.get('table_surface_evidence',[]):
        cloud=np.asarray(patch['points'],dtype=float);anchor=patch.get('anchor')
        if anchor and poses and anchor['id'] in poses:
            old=anchor['pose'];new=poses[anchor['id']];angle=new['yaw']-old['yaw'];c,s=math.cos(angle),math.sin(angle)
            cloud=cloud.copy();cloud[:,:2]=(cloud[:,:2]-[old['x'],old['y']])@np.array([[c,s],[-s,c]])+[new['x'],new['y']]
        points.extend(cloud.tolist())
    return points


def ambiguous_chair_fragment(instance, table):
    """A measured tabletop edge or isolated upright cannot establish a chair."""
    cloud = np.asarray(instance['points'], dtype=np.float32)
    top = np.asarray(table['points'], dtype=np.float32)
    if len(cloud) < 16 or len(top) < 30:
        return False

    height = float(np.median(top[:, 2]))
    bottom, upper = np.percentile(cloud[:, 2], [5, 95])
    # Table edges may expose a short vertical strip just below the top.
    edge = height - .10 <= bottom and height - .04 <= upper <= height + .025
    radius = np.linalg.norm(cloud[:, :2] - np.median(cloud[:, :2], axis=0), axis=1)
    # Only a slender support was observed. The attachment may be occluded;
    # this is an ambiguous fragment, with no asserted ownership by the table.
    support = upper <= height - .06 and upper - bottom >= .18 and np.percentile(radius, 95) <= .075
    if not (edge or support):
        return False
    hull = cv2.convexHull(top[:, :2].copy())
    if cv2.contourArea(hull) < .10:
        return False
    offset = np.array([cv2.pointPolygonTest(hull, (float(x), float(y)), True) for x, y in cloud[:, :2]])
    inside = offset >= 0 if support else offset >= -.055
    return float(np.mean(inside)) >= .9


def overlapping_table_surfaces(left,right):
    """Measured coplanar hull overlap, independent of descriptive label words.

    Partial views of one top may have different centroids. Nearby separate
    tops must not become one landmark merely because both are called mesa.
    This is correspondence evidence, not semantic confirmation or clearance.
    """
    try:
        clouds=[np.asarray(p['points'],dtype=np.float32) for p in (left,right)]
        if any(p.ndim!=2 or p.shape[1]!=3 or len(p)<3 or not np.isfinite(p).all() for p in clouds):return False
        if abs(float(np.median(clouds[0][:,2])-np.median(clouds[1][:,2])))>.04:return False
        hulls=[cv2.convexHull(p[:,:2].copy()) for p in clouds]
        areas=[float(cv2.contourArea(h)) for h in hulls]
        if min(areas)<.03:return False
        intersection,_=cv2.intersectConvexConvex(hulls[0],hulls[1])
        return float(intersection)/min(areas)>=.45
    except (KeyError,TypeError,ValueError,cv2.error):return False
