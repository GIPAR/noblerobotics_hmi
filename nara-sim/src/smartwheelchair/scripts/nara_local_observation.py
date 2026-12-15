"""Bounded odometry geometry for proposing fresh visual crops, not motion.

Global map observations remain authoritative for localization/navigation.
An odometry reference only predicts where to look in the next camera frame;
the caller still needs current depth and a fresh semantic interpretation.
"""
import math
import numpy as np


def _rigid(value):
    matrix=np.asarray(value,float)
    if (matrix.shape!=(4,4) or not np.isfinite(matrix).all()
            or not np.allclose(matrix[3],[0,0,0,1],atol=1e-7)
            or not np.allclose(matrix[:3,:3].T@matrix[:3,:3],np.eye(3),atol=1e-5)
            or not np.isclose(np.linalg.det(matrix[:3,:3]),1.,atol=1e-5)):
        raise ValueError('A finite rigid camera transform is required')
    return matrix


def _metadata(packet,capture):
    meta=capture['odometry_camera']
    if (not isinstance(meta['frame_id'],str) or not meta['frame_id'].strip()
            or not isinstance(meta['session_id'],str) or not meta['session_id'].strip()
            or type(meta['generation']) is not int or meta['generation']<0
            or not math.isfinite(meta['stamp_s']) or meta['stamp_s']<0
            or abs(meta['stamp_s']-float(packet[4]))>1e-6):
        raise ValueError('Odometry metadata must belong to this capture')
    return meta,_rigid(meta['transform']),_rigid(packet[3])


def _points(points,transform):
    points=np.asarray(points,float)
    if points.ndim!=2 or points.shape[1]!=3 or not len(points) or not np.isfinite(points).all():
        raise ValueError('Only finite observed points can be tracked')
    return (np.column_stack((points,np.ones(len(points))))@transform.T)[:,:3]


def local_observation(support,handle,packet,capture):
    """Copy observed support/handle into this capture's continuous odom frame."""
    try:
        meta,odom_camera,fixed_camera=_metadata(packet,capture)
        transform=odom_camera@np.linalg.inv(fixed_camera)
        normal=np.asarray(support['normal'],float)
        if normal.shape!=(3,) or not np.isfinite(normal).all() or not .99<=np.linalg.norm(normal)<=1.01:
            return None
        return {'scope':'short_term_crop_proposal_only',
            **{key:meta[key] for key in ('frame_id','session_id','generation','stamp_s')},
            'position':_points([support['position']],transform)[0].tolist(),
            'normal':(transform[:3,:3]@normal).tolist(),
            'surface_outline_3d':_points(support['surface_outline_3d'],transform).tolist(),
            'handle':{'position':_points([handle['position']],transform)[0].tolist(),
                      'points':_points(handle['points'],transform).tolist()}}
    except (ValueError,TypeError,KeyError,IndexError,np.linalg.LinAlgError):
        return None


def local_tracking_context(previous,packet,capture):
    """Use only same-session increasing captures no more than 60 s apart.

    No timestamps, global poses, semantic confidence or view counts are renewed.
    A restart/reset invalidates this reference, even when frame names repeat.
    """
    try:
        meta,odom_camera,fixed_camera=_metadata(packet,capture)
        if (previous['scope']!='short_term_crop_proposal_only'
                or any(previous[key]!=meta[key] for key in ('frame_id','session_id','generation'))
                or not 0<meta['stamp_s']-previous['stamp_s']<=60.):
            return None
        return {'basis':'odometry','geometry':previous,
                'optical_from_basis':np.linalg.inv(odom_camera),
                'fixed_to_basis':odom_camera@np.linalg.inv(fixed_camera)}
    except (ValueError,TypeError,KeyError,IndexError,np.linalg.LinAlgError):
        return None
