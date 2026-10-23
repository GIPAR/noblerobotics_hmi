"""Filtro geométrico independente do LLM; unidades em metros e segundos.

Footprint medido no URDF NARA, expresso no eixo de tração robot_footprint.
Não é uma garantia de tempo real nem substitui um freio embarcado.
"""
import math
import numpy as np

FOOTPRINT = (-.21, .97, -.33, .42)

def swept_collision(points, linear, angular, horizon=1.2, margin=.12):
    """Interseção conservadora com a trajetória de um corpo diferencial.

    O horizonte cobre reação e frenagem configuradas para baixas velocidades.
    Considera a extensão dianteira da cadeira, marcha à ré e rotação do corpo.
    """
    if not all(math.isfinite(v) for v in (linear, angular)):
        return True
    if linear == 0 and angular == 0:
        return False
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    if not len(points):
        return False
    if not np.isfinite(points).all():
        return True
    xmin, xmax, ymin, ymax = FOOTPRINT
    # A point outside this swept bounding circle cannot intersect the body.
    # Remove distant wall returns before the 25 orientation tests.
    radius=math.hypot(max(abs(xmin),abs(xmax))+margin,max(abs(ymin),abs(ymax))+margin)+abs(linear)*horizon
    points=points[np.sum(points*points,axis=1)<=radius*radius]
    if not len(points):return False
    def clearance(px,py):
        return np.hypot(np.maximum(np.maximum(xmin-px,px-xmax),0),
                        np.maximum(np.maximum(ymin-py,py-ymax),0))
    initial_clearance=clearance(points[:,0],points[:,1])
    # A nearby point in the braking margin can deadlock every command at t=0.
    # Permit only straight, slow egress when actual body clearance >= 2 cm and
    # every point already in that margin gets monotonically farther away. Never
    # permit turning out of a margin violation or entering an occupied body.
    initial_margin=(initial_clearance<margin)
    egress=angular==0 and abs(linear)<=.10 and np.all(initial_clearance[initial_margin]>=.02)
    previous_clearance=initial_clearance
    for t in np.linspace(0, horizon, 25):
        theta = angular*t
        if abs(angular) > 1e-6:
            x = linear/angular*math.sin(theta)
            y = linear/angular*(1-math.cos(theta))
        else:
            x, y = linear*t, 0
        c, s = math.cos(theta), math.sin(theta)
        dx, dy = points[:, 0]-x, points[:, 1]-y
        px, py = c*dx+s*dy, -s*dx+c*dy
        overlap=(px >= xmin-margin) & (px <= xmax+margin) & (py >= ymin-margin) & (py <= ymax+margin)
        if np.any(overlap):
            distances=clearance(px,py)
            if not egress or np.any(overlap & ~initial_margin) or np.any(distances[initial_margin]<previous_clearance[initial_margin]-1e-6):
                return True
            if t>0 and np.any(distances[initial_margin]<=initial_clearance[initial_margin]):return True
            previous_clearance=distances
    return False
