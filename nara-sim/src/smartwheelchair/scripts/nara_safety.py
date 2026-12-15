"""Filtro geométrico independente do LLM; unidades em metros e segundos.

Footprint medido no URDF NARA, expresso no eixo de tração robot_footprint.
Não é uma garantia de tempo real nem substitui um freio embarcado.
"""
import math
from pathlib import Path
import sys
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[3]
if (_REPO_ROOT / 'core' / 'fast_kernels.py').is_file() and str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

try:
    from core import fast_kernels as _fast_kernels
    from core.fast_kernels import _py_swept_box_collision
except ImportError:
    _fast_kernels = None
    _py_swept_box_collision = None

FOOTPRINT = (-.21, .97, -.33, .42)
SAFETY_MARGIN = .12

def limit_velocity(points,linear,angular):
    """Preserve safe commands, or slow a fully rechecked swept trajectory.

    Both the gateway and the independent final writer apply this same check.
    This never bypasses sensor freshness or an emergency latch at either caller.
    """
    if not swept_collision(points,linear,angular):return linear,angular,'clear'
    if math.isfinite(linear) and linear<0 and angular==0:
        slow=max(linear,-.08)
        if not swept_collision(points,slow,0.):return slow,0.,'slow_reverse'
    if math.isfinite(linear) and math.isfinite(angular):
        # Scale BOTH components: no new turn, direction or curvature. Keep
        # the same body, margin and full horizon. A violation at t=0 cannot
        # become free by reducing speed; only an anticipated collision can.
        for factor in (.5,.25,.125):
            v,w=float(linear*factor),float(angular*factor)
            if abs(v)<.002 and abs(w)<.01:continue
            if not swept_collision(points,v,w):return v,w,'slow_motion'
    return 0.,0.,'blocked'

def _finite_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def swept_collision(points, linear, angular, horizon=1.2, margin=SAFETY_MARGIN):
    """Interseção conservadora com a trajetória de um corpo diferencial.

    O horizonte cobre reação e frenagem configuradas para baixas velocidades.
    Considera a extensão dianteira da cadeira, marcha à ré e rotação do corpo.
    Qualquer parâmetro inválido/NaN ou nuvem malformada falha fechado (True).
    """
    if not all(_finite_number(v) for v in (linear, angular, horizon, margin)):
        return True
    if horizon < 0 or margin < 0:
        return True
    if linear == 0 and angular == 0:
        return False
    try:
        arr = np.asarray(points, dtype=float)
    except (TypeError, ValueError):
        return True
    if arr.size == 0:
        if arr.ndim == 1 or (arr.ndim == 2 and arr.shape[1] == 2):
            return False
        return True
    if arr.ndim != 2 or arr.shape[1] != 2:
        return True
    if not np.isfinite(arr).all():
        return True
    if _fast_kernels is not None:
        return _fast_kernels.swept_box_collision(
            arr, float(linear), float(angular), float(horizon), float(margin), FOOTPRINT
        )
    if _py_swept_box_collision is None:
        return True
    return _py_swept_box_collision(arr, float(linear), float(angular), float(horizon), float(margin), *FOOTPRINT)
