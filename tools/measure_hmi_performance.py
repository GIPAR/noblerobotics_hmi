"""Read-only live workload. Never releases control, sends motion or resets maps."""
import argparse,concurrent.futures,json,os,statistics,subprocess,time
from pathlib import Path
import requests

def main():
 p=argparse.ArgumentParser();p.add_argument('--seconds',type=int,default=12);p.add_argument('--out',required=True);a=p.parse_args()
 base='http://localhost:8000';session=requests.Session()
 r=session.post(base+'/api/login-form',data={'username':'gipar','password':os.getenv('NARA_HMI_PASSWORD','usergipar')},timeout=5);r.raise_for_status()
 profile=next(r for r in session.get(base+'/api/robots',timeout=5).json()['robots'] if r['transport']=='gateway')
 pid=int(subprocess.check_output(['docker','inspect','-f','{{.State.Pid}}','nara_hmi_gateway']))
 def ticks():
  fields=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split();return int(fields[11])+int(fields[12])
 def stream(slot):
  with session.get(base+'/api/robots/'+profile['id']+'/camera/'+slot,stream=True,timeout=(3,5)) as r:
   r.raise_for_status();start=time.monotonic();buf=b'';times=[];size=0;marker=b'Content-Type: image/jpeg'
   for data in r.iter_content(4096):
    size+=len(data);buf+=data
    while marker in buf:
     _,buf=buf.split(marker,1);times.append(time.monotonic())
    buf=buf[-len(marker):]
    if time.monotonic()-start>=a.seconds:break
   gaps=[b-a for a,b in zip(times,times[1:])]
   return {'frames':len(times),'fps':round((len(times)-1)/(times[-1]-times[0]),2) if len(times)>1 else 0,'max_gap_ms':round(max(gaps,default=0)*1000,1),'bytes_per_s':round(size/(time.monotonic()-start))}
 before=ticks();t=time.monotonic();latencies=[];ages=[]
 with concurrent.futures.ThreadPoolExecutor(2) as pool:
  streams={slot:pool.submit(stream,slot) for slot in ['main','secondary']}
  while time.monotonic()-t<a.seconds:
   start=time.monotonic();r=session.get(base+'/api/perception/detections',timeout=5);r.raise_for_status();d=r.json()
   latencies.append((time.monotonic()-start)*1000);ages.append(d.get('age_s'));time.sleep(.3)
  images={slot:f.result() for slot,f in streams.items()}
 elapsed=time.monotonic()-t;cpu=(ticks()-before)/os.sysconf('SC_CLK_TCK')/elapsed*100
 m=session.get(base+'/api/mapping',timeout=10).json()
 result={'duration_s':round(elapsed,1),'streams':images,'gateway_cpu_percent':round(cpu,1),'detection_http_median_ms':round(statistics.median(latencies),2),'detection_http_max_ms':round(max(latencies),2),'analysis_ages_s':ages,'detector':m.get('status',{}).get('door_detector'),'scope':'local loopback, two authenticated MJPEG clients plus detection polls; CPU includes background SLAM gateway work; not camera-to-display latency'}
 Path(a.out).write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
