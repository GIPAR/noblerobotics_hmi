"""Bounded, opt-in Gazebo acceptance. Always latches stop in finally."""
import argparse, concurrent.futures, json, math, subprocess, time, urllib.request, urllib.error
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def api(path,body=None,timeout=100):
    data=None if body is None else json.dumps(body).encode()
    request=urllib.request.Request('http://127.0.0.1:8000'+path,data=data,headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(request,timeout=timeout) as response:return json.load(response)

def resume():
    deadline=time.monotonic()+20
    while True:
        try:return api('/api/control/resume',{})
        except urllib.error.HTTPError as error:
            if error.code!=409 or time.monotonic()>deadline:raise
            time.sleep(.5)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--allow-simulated-motion',action='store_true');args=parser.parse_args()
    if not args.allow_simulated_motion:raise SystemExit('Motion requires --allow-simulated-motion')
    running=subprocess.check_output(['docker','inspect','-f','{{.State.Running}}','nara_research_sim'],text=True).strip()
    if running!='true':raise SystemExit('Gazebo container is not running')
    report={'nav2_controller':subprocess.check_output(['docker','exec','nara_navigation_stack','bash','-c','source /opt/ros/jazzy/setup.bash; ros2 param get /noblenara/alfa/controller_server FollowPath.plugin'],text=True).strip(),'environment':'Gazebo Harmonic, NARA alfa','started_at':time.time(),'checks':{}}
    target=ROOT/'nara-sim/evidence/cognitive-demo.json'
    try:
        resume();before=api('/api/state')
        start=time.monotonic();reply=api('/api/chat',{'message':'ande 0,8 metros para frente'})
        after=api('/api/state');distance=math.hypot(after['x']-before['x'],after['y']-before['y'])
        report['metric_move']={'requested_m':.8,'odom_displacement_m':distance,'reply':reply,'elapsed_s':time.monotonic()-start,'motion':after['motion'],'decision':after['decision']}
        report['checks']['metric_move']=abs(distance-.8)<.12 and after['motion']['status']=='completed'
        with concurrent.futures.ThreadPoolExecutor() as pool:
            movement=pool.submit(api,'/api/chat',{'message':'ande 2 metros'})
            # Wait for THIS motion, not a fixed delay or the previous result.
            deadline=time.monotonic()+15
            while True:
                moving_state=api('/api/state');motion=moving_state.get('motion',{})
                if motion.get('requested_m')==2. and motion.get('status')=='running' and motion.get('traveled_m',0)>.05:break
                if movement.done() or time.monotonic()>deadline:raise RuntimeError('Second motion did not start; cannot validate interruption')
                time.sleep(.05)
            start=time.monotonic();stop=api('/api/chat',{'message':'frear'},timeout=5)
            elapsed=time.monotonic()-start;cancelled=movement.result(timeout=6);state=api('/api/state')
            report['stop']={'response_latency_s':elapsed,'reply':stop,'interrupted_reply':cancelled,'latched':state['stop_latched'],'progress_before_stop_m':moving_state['motion']['traveled_m']}
            report['checks']['stop']=elapsed<2 and moving_state['motion']['traveled_m']>.05 and state['stop_latched'] and state['motion']['status']=='interrupted'
        report['sensors']=api('/api/chat',{'message':'Quais sensores você tem?'})
        deadline=time.monotonic()+35
        while True:
            mapping=api('/api/mapping/graph.json')
            if mapping.get('visual_observation') and mapping['status'].get('vlm',{}).get('state')=='ready':break
            if time.monotonic()>deadline:break
            time.sleep(1)
        report['perception']={k:mapping.get(k) for k in ('status','perception_events','visual_observation')}
        if report['perception']['visual_observation']:report['perception']['visual_observation'].pop('image',None)
        report['checks']['vlm']=bool(mapping.get('visual_observation')) and mapping['status'].get('vlm',{}).get('state')=='ready'
        resume();start=api('/api/state');api('/api/explore/start',{})
        samples=[]
        for _ in range(15):
            time.sleep(2);state=api('/api/state');samples.append({k:state[k] for k in ('x','y','exploration')})
        report['exploration']={'samples':samples,'displacement_m':math.hypot(state['x']-start['x'],state['y']-start['y'])}
        report['checks']['exploration']=state['exploration']['active'] and state['exploration']['goals_sent']>0 and report['exploration']['displacement_m']>.1
        report['navigation']=api('/api/navigation')
        report['navigation'].pop('plan',None)
        report['graph']=api('/api/orchestration')
    finally:
        report['final_stop']=api('/api/explore/stop',{})
        report['finished_at']=time.time();target.write_text(json.dumps(report,ensure_ascii=False,indent=2))
        print(json.dumps(report.get('checks'),ensure_ascii=False))
    return 0 if all(report['checks'].values()) else 1
if __name__=='__main__':raise SystemExit(main())
