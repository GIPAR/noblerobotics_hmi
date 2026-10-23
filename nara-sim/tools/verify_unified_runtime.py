"""Bounded integration check, simulator only. Always latches stop in finally."""
import json
import time
from pathlib import Path
import requests
import rclpy
from geometry_msgs.msg import Twist

BASE = 'http://127.0.0.1:8000'
OUT = Path('/workspace/docs/unified/evidence/runtime.json')

def get(path):
    response = requests.get(BASE + path, timeout=8)
    response.raise_for_status()
    return response.json()

def post(path, body=None):
    response = requests.post(BASE + path, json=body or {}, timeout=10)
    return {'code': response.status_code, 'body': response.json()}

rclpy.init()
node = rclpy.create_node('nara_unified_validation')
commands = []
sub = node.create_subscription(Twist, '/noblenara/alfa/cmd_vel',
    lambda msg: commands.append((time.monotonic(), msg.linear.x, msg.angular.z)), 10)

def spin(seconds):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=.05)

report = {'test': 'bounded_simulation_integration', 'time_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
try:
    spin(3)
    publishers = node.get_publishers_info_by_topic('/noblenara/alfa/cmd_vel')
    report['final_publishers'] = [p.node_name for p in publishers]
    assert report['final_publishers'] == ['nara_safety_bridge'], report['final_publishers']
    report['initial'] = get('/api/state')
    assert report['initial']['stop_latched']
    report['navigation'] = get('/api/navigation')
    mapping = get('/api/mapping')
    report['perception'] = {k: mapping[k] for k in ('status', 'sensor_age_s', 'geometry_source', 'persistence')}
    report['description'] = (mapping.get('visual_observation') or {}).get('description')
    assert mapping['status']['sensor'] == 'ready'
    assert report['navigation']['server_ready']
    report['start'] = post('/api/explore/start')
    for _ in range(12):
        spin(1)
        report.setdefault('samples', []).append(get('/api/state'))
finally:
    stopped_at = time.monotonic()
    report['stop'] = post('/api/explore/stop')
    report['stop_http_ms'] = round((time.monotonic() - stopped_at)*1000, 2)
    spin(1)
    report['final'] = get('/api/state')
    after = [c for c in commands if c[0] >= stopped_at+.2]
    report['stationary_after_200ms'] = bool(after) and all(abs(c[1])+abs(c[2]) < 1e-8 for c in after)
    report['nonzero_command_count'] = sum(abs(c[1])+abs(c[2]) > 1e-8 for c in commands)
    old_epoch = report.get('initial', {}).get('motion_epoch', 0)
    report['stale_motion'] = post('/api/motion', {'linear':.1,'angular':0,'motion_epoch':old_epoch})
    report['orchestration'] = get('/api/orchestration')
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    node.destroy_node()
    rclpy.shutdown()
    print(json.dumps({k:report.get(k) for k in ('final_publishers','start','stop_http_ms','stationary_after_200ms','nonzero_command_count','stale_motion')}, ensure_ascii=False))

assert report['start']['code'] == 200, report['start']
assert report['final']['stop_latched'] and report['stationary_after_200ms']
assert report['stale_motion']['code'] == 409
