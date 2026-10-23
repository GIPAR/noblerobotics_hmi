"""Calibrated door-frame detector for NARA's simulated museum.

Uses RGB/registered depth, never world coordinates or object names from Gazebo.
The HSV profile is specific to the blue-grey frames in this scenario. It is not
an open-world detector and must be recalibrated/evaluated before real deployment.
"""
import cv2
import numpy as np
from nara_place_geometry import visual_door_geometry


def frame_proposals(rgb):
    hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
    mask=cv2.inRange(hsv,np.array([85,40,25]),np.array([115,180,190]))
    h,w=mask.shape
    # Vertical components survive this opening; solid blue panels are rejected
    # below by checking the opening between two thin, tall jambs.
    jambs=[]
    # In perspective a sloping lintel remains attached to the nearer jamb.
    # Longer openings remove that lintel; multiple scales retain distant doors.
    for fraction in (.1,.25,.45):
        vertical=cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((max(20,int(h*fraction)),2),np.uint8))
        _,_,stats,_=cv2.connectedComponentsWithStats(vertical,8)
        for x,y,bw,bh,area in stats[1:]:
            if bh>=h*.16 and 2<=bw<=w*.08 and bh/bw>4:
                candidate=tuple(map(int,(x,y,bw,bh)))
                if not any(abs(x-a[0])<5 and abs(bw-a[2])<5 for a in jambs):jambs.append(candidate)
    results=[]
    for left in jambs:
        for right in jambs:
            x,y,bw,bh=left;rx,ry,rw,rh=right
            gap=rx-x-bw
            if not w*.04<gap<w*.65:continue
            top=max(y,ry);bottom=min(y+bh,ry+rh)
            if bottom-top<h*.16 or min(bh,rh)/max(bh,rh)<.5:continue
            # The lintel is approximately horizontal in the rectified camera.
            band=mask[max(0,min(y,ry)-h//24):min(h,max(y,ry)+h//24+1),x+ bw:rx]
            if not band.size or np.mean(np.max(band,axis=0)>0)<.7:continue
            opening=mask[top+max(3,(bottom-top)//6):bottom-3,x+bw+2:rx-2]
            if not opening.size or np.mean(opening>0)>.3:continue
            results.append({'bbox':[(x+bw/2)/w,top/h,(rx+rw/2)/w,bottom/h],
                            'state':'unknown','source':'opencv_rgbd_frame'})
    return results[:12]


def detect_doors(rgb,depth,k,transform):
    measured=[]
    for proposal in frame_proposals(rgb):
        door=visual_door_geometry(proposal,depth,k,transform)
        if door is None:continue
        l,t,r,b=proposal['bbox'];h,w=depth.shape
        interior=depth[int((t+.25*(b-t))*h):int((b-.15*(b-t))*h),
                       int((l+.2*(r-l))*w):int((r-.2*(r-l))*w)]
        valid=interior[np.isfinite(interior)&(interior>.25)]
        if valid.size<20:continue
        # Opening must have depth beyond its frame, not a flat coloured panel.
        jamb_depth=[]
        for edge in (l,r):
            strip=depth[int((t+.15*(b-t))*h):int((b-.1*(b-t))*h),max(0,int(edge*w)-2):int(edge*w)+3]
            values=strip[np.isfinite(strip)&(strip>.25)]
            if values.size:jamb_depth.append(float(np.median(values)))
        if len(jamb_depth)!=2 or np.percentile(valid,60)<max(jamb_depth)+.25:continue
        door.update(source='opencv_rgbd_frame',state='open',bbox=proposal['bbox'],
                    detector_profile='museum_bluegrey_frames_v1')
        if not any(np.hypot(door['x']-p['x'],door['y']-p['y'])<.5 for p in measured):measured.append(door)
    return measured
