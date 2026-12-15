"""Kinematics for the configured study avatar, independent of any door world.

Input is a measured handle point transformed into base_link, never a fixture
coordinate. This does not establish collision-free arm trajectories or grip.
"""
import math
import numpy as np

SHOULDER=np.array([-.12,-.195,.99])
LENGTHS=(.26,.27)
LIMITS=((-1.8,1.8),(-1.8,.3),(-1.8,.1))
JOINTS=('occupant_shoulder_yaw','occupant_shoulder_pitch','occupant_elbow')
WRIST_LIMIT=(-1.8,1.8)
CLAMP_LIMITS=((-.02,.04),(-.04,.02))
ALL_JOINTS=(*JOINTS,'occupant_wrist_pitch','occupant_front_clamp','occupant_back_clamp')
GRIP_TANGENTIAL_OFFSET=.08


def _rot_z_y(yaw,pitch):
    cy,sy=math.cos(yaw),math.sin(yaw);cp,sp=math.cos(pitch),math.sin(pitch)
    return np.array([[cy,-sy,0.],[sy,cy,0.],[0.,0.,1.]])@np.array([[cp,0.,sp],[0.,1.,0.],[-sp,0.,cp]])


def link_frames(joints):
    """Calibrated origins and orientations of the study arm chain in ``base_link``."""
    names=(*JOINTS,'occupant_wrist_pitch')
    values=[float(joints[n]) for n in names]
    if not all(math.isfinite(v) for v in values):
        raise ValueError('Non-finite joint measurement')
    limits=(*LIMITS,WRIST_LIMIT)
    if any(v<low-.002 or v>high+.002 for v,(low,high) in zip(values,limits)):
        raise ValueError('Joint outside study calibration')
    yaw,pitch,elbow,wrist=values
    r_shoulder=_rot_z_y(yaw,0.)
    r_upper=_rot_z_y(yaw,pitch)
    r_forearm=_rot_z_y(yaw,pitch+elbow)
    r_hand=_rot_z_y(yaw,pitch+elbow+wrist)
    elbow_origin=SHOULDER+r_upper@np.array([0.,0.,-LENGTHS[0]])
    wrist_origin=elbow_origin+r_forearm@np.array([0.,0.,-LENGTHS[1]])
    return {
        'occupant_shoulder':{'origin':SHOULDER.copy(),'rotation':r_shoulder},
        'occupant_upper_arm':{'origin':SHOULDER.copy(),'rotation':r_upper},
        'occupant_forearm':{'origin':elbow_origin,'rotation':r_forearm},
        'occupant_wrist':{'origin':wrist_origin,'rotation':r_hand},
        'occupant_hand':{'origin':wrist_origin,'rotation':r_hand},
    }


def joint_reference_ramp(targets,measured,previous_references,*,step_rad=.002):
    """Bound changes in the controller reference across adjacent waypoints.

    Measured joints can lag under load; they are a fallback only when no target
    has been sent. Feedback still decides arrival and force/contact vetoes.
    """
    start={n:float(previous_references[n] if n in previous_references else measured[n]) for n in targets}
    if not targets or not .0005<=step_rad<=.02 or not all(math.isfinite(v) for v in [*start.values(),*targets.values()]):
        raise ValueError('Invalid joint ramp')
    steps=max(1,math.ceil(max(abs(v-start[n]) for n,v in targets.items())/step_rad))
    return [{n:start[n]+(v-start[n])*i/steps for n,v in targets.items()} for i in range(1,steps+1)]


def forward(joints):
    yaw,pitch,elbow=[float(joints[n]) for n in JOINTS]
    l1,l2=LENGTHS
    radius=-l1*math.sin(pitch)-l2*math.sin(pitch+elbow)
    z=-l1*math.cos(pitch)-l2*math.cos(pitch+elbow)
    return SHOULDER+np.array([radius*math.cos(yaw),radius*math.sin(yaw),z])


def inverse(target):
    try:
        point=np.asarray(target,dtype=float)
        if point.shape!=(3,) or not np.isfinite(point).all():return None
        x,y,z=point-SHOULDER;radius=math.hypot(x,y);l1,l2=LENGTHS
        cosine=(radius*radius+z*z-l1*l1-l2*l2)/(2*l1*l2)
        if not -1.-1e-8<=cosine<=1.+1e-8:return None
        elbow=-math.acos(max(-1.,min(1.,cosine)))
        yaw=math.atan2(y,x)
        pitch=math.atan2(-radius,-z)-math.atan2(l2*math.sin(elbow),l1+l2*math.cos(elbow))
        values=(yaw,pitch,elbow)
        if any(not low<=v<=high for v,(low,high) in zip(values,LIMITS)):return None
        result=dict(zip(JOINTS,values))
        return result if np.linalg.norm(forward(result)-point)<1e-5 else None
    except (ValueError,TypeError,KeyError):return None


def grip_position(joints):
    """Centre between study fingertip pads, offset from the wrist/forearm."""
    yaw=float(joints['occupant_shoulder_yaw'])
    return forward(joints)+GRIP_TANGENTIAL_OFFSET*np.array([-math.sin(yaw),math.cos(yaw),0.])


def wrist_for_grip(target):
    target=np.asarray(target,dtype=float);delta=target-SHOULDER
    radius=math.hypot(delta[0],delta[1]);offset=GRIP_TANGENTIAL_OFFSET
    if radius<=offset:return None
    yaw=math.atan2(delta[1],delta[0])-math.asin(offset/radius)
    wrist_radius=math.sqrt(radius*radius-offset*offset)
    return SHOULDER+np.array([wrist_radius*math.cos(yaw),wrist_radius*math.sin(yaw),delta[2]])


def _track_grip(points, step_m):
    """Discretize the Cartesian segments, validating the full chain at each point."""
    waypoints = [points[0]]
    for start, end in zip(points, points[1:]):
        steps = max(1, math.ceil(np.linalg.norm(end - start) / step_m))
        if steps > 100:
            return None
        waypoints.extend(start + (end - start) * i / steps for i in range(1, steps + 1))
    result = []
    for point in waypoints:
        wrist_target = wrist_for_grip(point)
        joints = inverse(wrist_target) if wrist_target is not None else None
        if joints is None:
            return None
        wrist = -math.pi / 2 - joints['occupant_shoulder_pitch'] - joints['occupant_elbow']
        if not -1.8 <= wrist <= 1.8:
            return None
        result.append({**joints, 'occupant_wrist_pitch': wrist})
    return result


def vertical_approach(handle_in_base,*,start_grip=None,clearance_m=.25,step_m=.01):
    """Study gripper trajectory above a localized handle, then vertically down.

    IK and wrist limits must hold at every point. Caller must still validate
    swept collision space and sensor freshness; geometry alone is not consent.
    The initial inside lift is a waypoint, not a teleport or a measured pose.
    """
    try:
        target=np.asarray(handle_in_base,dtype=float)
        if target.shape!=(3,) or not np.isfinite(target).all():return None
        if not .15<=clearance_m<=.30 or not .005<=step_m<=.02:return None
        delta=target-SHOULDER;radius=math.hypot(delta[0],delta[1])
        if radius<.25:return None
        direction=delta[:2]/radius
        # Preserve the lateral palm offset without demanding extra shoulder
        # yaw near the torso. Reserve 6 cm of horizontal approach workspace.
        inside=SHOULDER[:2]+direction*max(.25,radius-.06)
        above=target.copy();above[2]+=clearance_m
        first=np.array([*inside,above[2]])
        if start_grip is not None:
            start_grip=np.asarray(start_grip,dtype=float)
            if start_grip.shape!=(3,) or not np.isfinite(start_grip).all():return None
        points=[first,above,target] if start_grip is None else [start_grip,first,above,target]
        return _track_grip(points,step_m)
    except (ValueError,TypeError,IndexError):return None


def staged_grip_approach(handle_in_base, *, start_grip, setback_m, sidestep_m, rise_m):
    """Join a raised start to a grip with a level final approach, for depth checking."""
    target, start = np.asarray(handle_in_base, dtype=float), np.asarray(start_grip, dtype=float)
    if (target.shape != (3,) or start.shape != (3,) or not np.isfinite([target, start]).all()
            or not .04 <= setback_m <= .13 or not abs(sidestep_m) <= .08 or not .10 <= rise_m <= .25):
        return None
    heading = target[:2] - SHOULDER[:2]
    distance = np.linalg.norm(heading)
    if distance < .25:
        return None
    heading /= distance
    sideways = np.array([-heading[1], heading[0]])
    stage = target + np.r_[-setback_m * heading + sidestep_m * sideways, 0.]
    raised = stage + [0., 0., rise_m]
    return _track_grip([start, raised, stage, target], .01)


def raised_preparation(handle_in_base):
    """Study preparation: lift folded toward the front, then turn above grip.

    Turning the resting hand toward a nearby handle before lifting can sweep
    the finger pads through the handle. This order keeps that lateral turn
    above the target. Still requires observed swept-space checks and force
    feedback; it is not an anatomical or universal collision certificate.
    """
    path=vertical_approach(handle_in_base,clearance_m=.25)
    if not path:return None
    yaw=path[0]['occupant_shoulder_yaw']
    lifted={'occupant_shoulder_yaw':0.,'occupant_shoulder_pitch':-1.55,
            'occupant_elbow':-1.75,'occupant_wrist_pitch':-math.pi/2+1.55+1.75}
    if grip_position(lifted)[2]<float(handle_in_base[2])+.15:return None
    # The measured folded pose is the start of the trajectory. Resetting
    # pitch and wrist here would lower the wider gripper into the thigh.
    return [{'occupant_shoulder_yaw':0.},
            {'occupant_elbow':-1.75},
            {'occupant_shoulder_pitch':lifted['occupant_shoulder_pitch'],
             'occupant_wrist_pitch':lifted['occupant_wrist_pitch']},
            {'occupant_shoulder_yaw':yaw}]


def lift_before_open_preparation(rest, open_jaws, preparation):
    """Build preparation waypoints that lift folded above the lap before opening jaws.

    Keeps the resting finger pads closed while clearing the thigh and armrest,
    then opens ``open_jaws`` at the raised folded height before turning yaw
    toward the observed handle. Reaches the identical terminal pose as
    ``grip_trajectory(rest, open_jaws, preparation, [])``.
    """
    prepared = [dict(rest)]
    opened = False
    for change in preparation:
        yaw_target = change.get('occupant_shoulder_yaw')
        if not opened and yaw_target is not None and abs(float(yaw_target)) > .1:
            prepared.append({**prepared[-1], **open_jaws})
            opened = True
        prepared.append({**prepared[-1], **change})
    if not opened:
        prepared.append({**prepared[-1], **open_jaws})
    return prepared


def pre_straddle_standoff_approach(
    handle_in_base, *, start_grip, standoff_m=.05, setback_m=.04, sidestep_m=.08, rise_m=.10
):
    """Split a staged approach into a standoff segment (>=40 mm clear) and final straddle."""
    try:
        target = np.asarray(handle_in_base, dtype=float)
        start = np.asarray(start_grip, dtype=float)
        if (target.shape != (3,) or start.shape != (3,) or not np.isfinite([target, start]).all()
                or not .04 <= standoff_m <= .12 or not .04 <= setback_m <= .13
                or not abs(sidestep_m) <= .08 or not .10 <= rise_m <= .25):
            return None
        heading = target[:2] - SHOULDER[:2]
        distance = float(np.linalg.norm(heading))
        if distance < .25:
            return None
        heading = heading / distance
        sideways = np.array([-heading[1], heading[0]])
        stage = target + np.r_[-setback_m * heading + sidestep_m * sideways, 0.]
        raised = stage + np.array([0., 0., rise_m])
        delta = target - stage
        delta_norm = float(np.linalg.norm(delta))
        if delta_norm <= standoff_m + 1e-4:
            standoff = stage.copy()
        else:
            standoff = target - delta * (standoff_m / delta_norm)
        standoff_path = _track_grip([start, raised, stage, standoff], .01)
        if not standoff_path:
            return None
        straddle_path = _track_grip([standoff, target], .01)
        if not straddle_path:
            return None
        return {
            'standoff_point': standoff,
            'standoff_path': standoff_path,
            'straddle_path': straddle_path,
        }
    except (ValueError, TypeError, IndexError):
        return None


def observed_grip_paths(centre, surface_points):
    """Propose nearby measured contact sites with the full study approach."""
    centre = np.asarray(centre, dtype=float)
    if centre.shape != (3,) or not np.isfinite(centre).all():
        return
    surface = np.asarray(surface_points, dtype=float)
    nearby = []
    if surface.ndim == 2 and surface.shape[1] == 3:
        distances = np.linalg.norm(surface - centre, axis=1)
        nearby = [surface[i] for i in np.argsort(distances) if .004 <= distances[i] <= .03]
    accepted = []
    for target in [centre, *nearby]:
        if any(np.linalg.norm(target - other) < .004 for other in accepted):
            continue
        path = vertical_approach(target, clearance_m=.25)
        preparation = raised_preparation(target) if path else None
        if path and preparation:
            accepted.append(target)
            yield target, path, preparation
            if len(accepted) == 8:
                break

