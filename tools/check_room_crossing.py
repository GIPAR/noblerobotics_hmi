"""Opt-in traversal test using a previously observed RGB-D portal, not world truth."""
import argparse,json,math,time,subprocess
from pathlib import Path
from check_cognitive_demo import api,resume

def main():
    p=argparse.ArgumentParser();p.add_argument('--allow-simulated-motion',action='store_true');a=p.parse_args()
    if not a.allow_simulated_motion:raise SystemExit('Requires --allow-simulated-motion')
    report={'nav2_controller':subprocess.check_output(['docker','exec','nara_navigation_stack','bash','-c','source /opt/ros/jazzy/setup.bash; ros2 param get /noblenara/alfa/controller_server FollowPath.plugin'],text=True).strip()};out=Path(__file__).resolve().parents[1]/'nara-sim/evidence/room-crossing-live.json'
    try:
        memory=api('/api/mapping/graph.json')['semantic_memory'];before={e.get('event_id',json.dumps(e,sort_keys=True)) for e in memory['crossing_events']}
        # Last localized pose is in the same SLAM frame as the portal.
        x,y,_=memory['last_visit_pose'];portals=[p for p in memory['portals'] if p.get('tracking_status')=='confirmed' and 1.5<p['width_m']<2.5]
        portal=min(portals,key=lambda p:math.hypot(x-p['x'],y-p['y']))
        if math.hypot(x-portal['x'],y-portal['y'])>6:raise RuntimeError('No nearby observed portal')
        nx,ny=math.cos(portal['yaw']),math.sin(portal['yaw']);side=1 if nx*(x-portal['x'])+ny*(y-portal['y'])>0 else -1
        goal={'x':portal['x']-side*nx*2.,'y':portal['y']-side*ny*2.,'yaw':math.atan2(-side*ny,-side*nx)}
        report.update(start=[x,y],portal_id=portal['id'],goal=goal,started_at=time.time());resume()
        approach={'x':portal['x']+side*nx*2.5,'y':portal['y']+side*ny*2.5,'yaw':goal['yaw']}
        report['approach']=approach
        report['approach_dispatch']=api('/api/navigation/goal',approach)
        deadline=time.monotonic()+60
        while time.monotonic()<deadline:
            time.sleep(1);nav=api('/api/navigation')
            if not nav['active']:break
        report['approach_status']=nav['status']
        if nav['status']!='succeeded':raise RuntimeError('Approach failed; crossing not attempted')
        report['dispatch']=api('/api/navigation/goal',goal);deadline=time.monotonic()+90
        while time.monotonic()<deadline:
            time.sleep(1);nav=api('/api/navigation')
            if not nav['active']:break
        report['navigation']={k:nav[k] for k in ('status','detail','goal','events')}
        after=api('/api/mapping/graph.json');report['new_room_events']=[e for e in after['semantic_memory']['crossing_events'] if e.get('event_id',json.dumps(e,sort_keys=True)) not in before]
        report['perception_events']=after['perception_events'];report['navigation_passed']=nav['status']=='succeeded';report['passed']=report['navigation_passed'] and len(report['new_room_events'])==1
    finally:
        report['final_stop']=api('/api/explore/stop',{});out.write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k not in ('navigation','perception_events','new_room_events')}))
if __name__=='__main__':main()
