"""Reset exclusivo do simulador: reposiciona a cadeira e reinicia a origem/mapa.

Não teleporta uma cadeira física. Subprocessos e serviços têm prazo e rodam fora
do executor ROS / event loop web. Uma falha mantém o movimento bloqueado.
"""
import json
import os
from pathlib import Path
import re
import subprocess
import threading
import time
import uuid


class SimulationReset:
    def __init__(self, node, exploration):
        self.node = node
        self.exploration = exploration
        self.lock = threading.RLock()
        self.state = {'active': False, 'status': 'idle', 'detail': '', 'generation': 0}

    def snapshot(self):
        with self.lock:
            return dict(self.state)

    def update(self, **values):
        with self.lock:
            self.state.update(values)

    def start(self):
        with self.node.lock, self.lock:
            if self.state['active']:
                return False, 'O reset já está em andamento'
            if getattr(self.node,'map_backup_in_progress',False):return False,'Aguarde o backup SLAM antes do reset'
            self.node.reset_in_progress = True
            self.node.stop_robot()
            self.exploration.cancel_event.set()
            self.state.update(active=True, status='stopping', detail='Parando a missão antes do reset')
            threading.Thread(target=self._run, name='nara-reset', daemon=True).start()
            return True, 'Reset iniciado; a cadeira voltará ao corredor e o mapa será reiniciado'

    def _call(self, service_name, service_type, request=None):
        client = self.node.create_client(service_type, service_name)
        try:
            if not client.wait_for_service(timeout_sec=3):
                raise RuntimeError('Serviço indisponível: ' + service_name)
            future = client.call_async(request if request is not None else service_type.Request())
            done = threading.Event()
            future.add_done_callback(lambda _: done.set())
            if not done.wait(6):
                future.cancel()
                raise RuntimeError('Serviço excedeu o prazo: ' + service_name)
            return future.result()
        finally:
            self.node.destroy_client(client)

    def _gazebo(self, operation, request, request_type):
        world = os.getenv('NARA_GZ_WORLD', 'nara_research')
        if not re.fullmatch(r'[\w-]+', world):
            raise ValueError('Nome de mundo inválido')
        env = dict(os.environ)
        env.setdefault('GZ_PARTITION', 'nara')
        result = subprocess.run(['gz', 'service', '-s', f'/world/{world}/{operation}',
            '--reqtype', request_type, '--reptype', 'gz.msgs.Boolean', '--timeout', '4000',
            '--req', request], capture_output=True, text=True, timeout=7, env=env)
        if result.returncode or 'data: true' not in result.stdout:
            raise RuntimeError('Gazebo não confirmou ' + operation + ': ' +
                               (result.stderr or result.stdout or 'sem resposta')[:160])

    def _archive(self):
        root = Path(os.getenv('NARA_RESET_DIR', '/workspace/nara-sim/evidence/resets'))
        root /= time.strftime('%Y%m%d-%H%M%S') + '-' + uuid.uuid4().hex[:6]
        root.mkdir(parents=True)
        try:
            (root / 'slam-map.zip').write_bytes(self.node.navigation.export_map())
        except ValueError:
            pass
        (root / 'rgbd-map.ply').write_text(self.node.mapping.export_ply())
        (root / 'session.json').write_text(json.dumps(self.node.mapping.memory.snapshot(), ensure_ascii=False))
        return str(root)

    def _verify_gazebo_origin(self):
        result=subprocess.run(['gz','model','-m',f'noblenara/{self.node.robot_codename}','-p'],
                              capture_output=True,text=True,timeout=7)
        match=re.search(r'\[([-+\d.eE ]+)\]\s*\n\s*\[([-+\d.eE ]+)\]',result.stdout)
        if result.returncode or not match:
            raise RuntimeError('Não foi possível verificar a pose física no Gazebo após reset')
        xyz=list(map(float,match[1].split()));rpy=list(map(float,match[2].split()))
        if abs(xyz[0])>.15 or abs(xyz[1])>.15 or abs(rpy[2])>.1:
            raise RuntimeError(f'Gazebo ainda fora da origem: {xyz}, orientação {rpy}')
        self.update(physical_pose={'x':xyz[0],'y':xyz[1],'yaw':rpy[2]})

    def _run(self):
        from std_srvs.srv import Empty, Trigger
        from nav2_msgs.srv import ClearEntireCostmap
        ns = f'/noblenara/{self.node.robot_codename}'
        paused = False
        try:
            deadline = time.monotonic() + 5
            while self.node.navigation.active and time.monotonic() < deadline:
                time.sleep(.05)
            if self.node.navigation.active:
                raise RuntimeError('Nav2 não confirmou o cancelamento; reset não executado')
            thread = self.exploration.thread
            if thread and thread.is_alive():
                thread.join(timeout=3)
                if thread.is_alive():
                    raise RuntimeError('Exploração ainda encerrando; tente resetar novamente')
            self.update(status='archiving', detail='Arquivando o mapa e as observações anteriores')
            archive = self._archive()
            self._call(ns + '/rtabmap/pause', Empty)
            paused = True
            self.node.mapping.begin_reset()
            self.update(status='repositioning', detail='Reposicionando a NARA no corredor principal')
            # Keep RGB-D rendering resources and simulation time intact. Reset
            # the ROS odometry origin after repositioning, rather than changing
            # physics pose alone and leaving the map in a conflicting frame.
            self._gazebo('set_pose', f'name: "noblenara/{self.node.robot_codename}" position: {{x: 0 y: 0 z: 0.1}} orientation: {{w: 1}}', 'gz.msgs.Pose')
            time.sleep(.3)
            self._verify_gazebo_origin()
            result=self._call(ns + '/reset_session_odometry', Trigger)
            if not result.success:
                raise RuntimeError(result.message)
            self._call(ns + '/rtabmap/reset', Empty)
            self.node.navigation.clear_session()
            for kind in ('local', 'global'):
                self._call(f'{ns}/{kind}_costmap/clear_entirely_{kind}_costmap', ClearEntireCostmap)
            self.exploration.clear_session()
            with self.node.lock:
                self.node.trajectory_points.clear()
                self.node.semantic_landmarks.clear()
                self.node.last_recorded_pos = (0, 0)
                self.node.last_vision = {}
                self.node.last_decision = {}
                self.node.mission_proposal = None
            # No comando de reset há intenção de reposicionar, não de começar a andar.
            self._call(ns + '/rtabmap/resume', Empty)
            paused = False
            self.node.mapping.end_reset()
            self.update(status='waiting', detail='Aguardando odometria e sensores após o reset')
            deadline = time.monotonic() + 8
            while time.monotonic() < deadline:
                with self.node.lock:
                    pose_ok = abs(self.node.current_x) < .15 and abs(self.node.current_y) < .15 and abs(self.node.current_yaw)<.1
                    sensors_ok = all(time.monotonic()-v < .5 for v in self.node.scan_times.values())
                if pose_ok and sensors_ok:
                    break
                time.sleep(.1)
            else:
                raise RuntimeError('Reset solicitado, mas pose/sensores ainda indisponíveis')
            with self.lock:
                self.state.update(status='done', generation=self.state['generation']+1,
                    detail='NARA no corredor. Novo mapa iniciado; clique Explorar para começar.', archive=archive)
        except Exception as exc:
            self.update(status='failed', detail=str(exc)[:300])
        finally:
            self.node.stop_robot()
            self.node.mapping.end_reset()
            if paused:
                try:
                    self._call(ns + '/rtabmap/resume', Empty)
                except Exception:
                    pass
            self.node.reset_in_progress = False
            self.update(active=False)
