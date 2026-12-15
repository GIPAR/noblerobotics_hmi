"""Reset exclusivo do simulador: reposiciona a cadeira e reinicia a origem/mapa.

Não teleporta uma cadeira física. Subprocessos e serviços têm prazo e rodam fora
do executor ROS / event loop web. Uma falha mantém o movimento bloqueado.
"""
from contextlib import nullcontext
import copy
import json
import os
from pathlib import Path
import re
import subprocess
import threading
import time
import uuid
import xml.etree.ElementTree as ET

SIM_RESET_HARDWARE_BLOCKED = 'Reset de simulação indisponível em hardware físico'
SIM_RESET_SHADOW_BLOCKED = ('[MODO SOMBRA] Reset de simulação indisponível: cadeira em modo somente '
                            'leitura; nenhum comando Gazebo é executado')
SIM_RESET_INVALID_PROFILE = 'Reset de simulação bloqueado: perfil de execução inválido'
_TRUE_TOKENS = {'1', 'true', 'yes', 'on'}
_FALSE_TOKENS = {'0', 'false', 'no', 'off'}


def _env_profile_block_reason(codename):
    """Profile-less fallback (unit-test/legacy nodes): same env contract as core.robot_profile."""
    try:
        from core.robot_profile import RobotRuntimeProfile
    except ImportError:
        RobotRuntimeProfile = None
    if RobotRuntimeProfile is not None:
        try:
            profile = RobotRuntimeProfile.from_env(codename)
        except ValueError:
            return SIM_RESET_INVALID_PROFILE
        if profile.shadow_mode:
            return SIM_RESET_SHADOW_BLOCKED
        if profile.is_real_chair or not profile.use_sim_time:
            return SIM_RESET_HARDWARE_BLOCKED
        return None
    shadow = os.getenv('NARA_SHADOW_MODE', '').strip().lower()
    if shadow and shadow not in _FALSE_TOKENS:
        return SIM_RESET_SHADOW_BLOCKED
    mode = os.getenv('NARA_ROBOT_PROFILE', '').strip().lower() or 'sim'
    if mode != 'sim':
        return SIM_RESET_HARDWARE_BLOCKED
    sim_time = os.getenv('NARA_USE_SIM_TIME', '').strip().lower()
    if sim_time and sim_time not in _TRUE_TOKENS:
        return SIM_RESET_HARDWARE_BLOCKED
    return None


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

    def hardware_block_reason(self):
        """Fail closed before any reset step or `gz` CLI on a physical/shadow chair.

        Returns a PT-BR reason when the reset must be refused, else None.
        """
        node = self.node
        profile = getattr(node, 'runtime_profile', None)
        if profile is not None and isinstance(getattr(profile, 'mode', None), str):
            if getattr(profile, 'shadow_mode', True) is not False:
                return SIM_RESET_SHADOW_BLOCKED
            if profile.mode != 'sim' or getattr(profile, 'use_sim_time', False) is not True:
                return SIM_RESET_HARDWARE_BLOCKED
        get_parameter = getattr(node, 'get_parameter', None)
        if callable(get_parameter):
            try:
                use_sim_time = get_parameter('use_sim_time').value
            except Exception:
                use_sim_time = None
            if use_sim_time is False:
                return SIM_RESET_HARDWARE_BLOCKED
        if profile is None or not isinstance(getattr(profile, 'mode', None), str):
            codename = getattr(node, 'robot_codename', None)
            return _env_profile_block_reason(codename if isinstance(codename, str) else 'alfa')
        return None

    def _refuse_on_hardware(self):
        reason = self.hardware_block_reason()
        if reason:
            raise RuntimeError(reason)

    def start(self):
        reason = self.hardware_block_reason()
        if reason:
            # Nothing is stopped, archived, paused or spawned: the request is refused.
            self.update(status='blocked', detail=reason)
            return False, reason
        with self.node.lock, self.lock:
            if self.state['active']:
                return False, 'O reset já está em andamento'
            if getattr(self.node,'map_backup_in_progress',False):return False,'Aguarde o backup SLAM antes do reset'
            self.node.reset_in_progress = True
            self.node.stop_robot()
            self.exploration.cancel_event.set()
            self.state.update(active=True, status='stopping', detail='Parando a missão antes do reset')
            threading.Thread(target=self._run, name='nara-reset', daemon=True).start()
            return True, 'Reset iniciado; a cadeira voltará à origem da sessão e o mapa será reiniciado'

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

    def _gazebo_env(self):
        env = dict(os.environ)
        env.setdefault('GZ_PARTITION', 'nara')
        return env

    def _active_world_path(self):
        for var in ('NARA_RUNTIME_WORLD_FILE', 'NARA_WORLD_FILE'):
            raw = os.getenv(var)
            if raw:
                path = Path(raw)
                if path.is_file():
                    return path
        return None

    def _world_name(self):
        explicit = os.getenv('NARA_GZ_WORLD')
        if explicit:
            if not re.fullmatch(r'[\w-]+', explicit):
                raise ValueError('Nome de mundo inválido')
            return explicit
        world_path = self._active_world_path()
        if world_path is not None:
            try:
                world = ET.parse(world_path).getroot().find('world')
                name = world.get('name') if world is not None else None
                if name:
                    if not re.fullmatch(r'[\w-]+', name):
                        raise ValueError('Nome de mundo inválido')
                    return name
            except ET.ParseError:
                pass
        return 'nara_research'

    def _gazebo(self, operation, request, request_type):
        self._refuse_on_hardware()
        world = self._world_name()
        env = self._gazebo_env()
        result = subprocess.run(['gz', 'service', '-s', f'/world/{world}/{operation}',
            '--reqtype', request_type, '--reptype', 'gz.msgs.Boolean', '--timeout', '4000',
            '--req', request], capture_output=True, text=True, timeout=7, env=env)
        if result.returncode or 'data: true' not in result.stdout:
            raise RuntimeError('Gazebo não confirmou ' + operation + ': ' +
                               (result.stderr or result.stdout or 'sem resposta')[:160])

    def _gazebo_topic(self, topic, message, message_type):
        self._refuse_on_hardware()
        if not re.fullmatch(r'/[\w/-]+', topic) or not re.fullmatch(r'[\w.]+', message_type):
            raise ValueError('Tópico ou tipo Gazebo inválido')
        result = subprocess.run(
            ['gz', 'topic', '-t', topic, '-m', message_type, '-p', message],
            capture_output=True, text=True, timeout=7, env=self._gazebo_env())
        if result.returncode:
            raise RuntimeError('Gazebo não publicou em ' + topic + ': ' +
                               (result.stderr or result.stdout or 'sem resposta')[:160])

    def _dynamic_fixtures(self):
        """Discover articulated non-static fixtures directly from the active world SDF."""
        world_path = self._active_world_path()
        if world_path is None:
            return []
        try:
            world = ET.parse(world_path).getroot().find('world')
        except (OSError, ET.ParseError):
            return []
        if world is None:
            return []
        fixtures = []
        for model in world.findall('model'):
            name = model.get('name') or ''
            if not re.fullmatch(r'[\w/-]+', name):
                continue
            if (model.findtext('static') or '').strip().lower() == 'true':
                continue
            joints = [j for j in model.findall('joint') if j.get('type') in {'prismatic', 'revolute'}]
            if not joints:
                continue
            controllers = []
            for plugin in model.findall('plugin'):
                if plugin.get('name') == 'gz::sim::systems::JointPositionController':
                    topic = (plugin.findtext('topic') or '').strip()
                    if topic:
                        initial = float(plugin.findtext('initial_position') or 0.0)
                        controllers.append((topic, initial))
            wrapper = ET.Element('sdf', version='1.9')
            wrapper.append(copy.deepcopy(model))
            fixtures.append({
                'name': name,
                'controllers': controllers,
                'sdf': ET.tostring(wrapper, encoding='unicode'),
            })
        return fixtures

    def _reset_dynamic_fixtures(self):
        for fixture in self._dynamic_fixtures():
            if fixture['controllers']:
                for topic, initial in fixture['controllers']:
                    self._gazebo_topic(topic, f'data: {initial}', 'gz.msgs.Double')
            else:
                name = fixture['name']
                self._gazebo('remove', f'name: "{name}" type: MODEL', 'gz.msgs.Entity')
                self._gazebo('create', f'sdf: {json.dumps(fixture["sdf"])} allow_renaming: false',
                             'gz.msgs.EntityFactory')

    def _arm_stow_targets(self):
        if os.getenv('NARA_ASSISTANCE_ARM') != '1' and not getattr(self.node, 'assistance_arm_enabled', False):
            return {}
        gripper = os.getenv('NARA_ASSISTANCE_GRIPPER', '1') == '1'
        if gripper:
            return {
                'occupant_shoulder_yaw': 0.0,
                'occupant_shoulder_pitch': -0.105,
                'occupant_elbow': -1.75,
                'occupant_wrist_pitch': 0.10,
                'occupant_front_clamp': 0.0,
                'occupant_back_clamp': 0.0,
            }
        return {
            'occupant_shoulder_yaw': 0.0,
            'occupant_shoulder_pitch': 0.0,
            'occupant_elbow': -1.57079632679,
            'occupant_wrist_pitch': 0.0,
        }

    def _reset_occupant_arm(self):
        targets = self._arm_stow_targets()
        if not targets:
            return
        prefix = f'/noblenara/{self.node.robot_codename}/occupant_arm'
        for joint, value in targets.items():
            self._gazebo_topic(f'{prefix}/{joint}/target', f'data: {value}', 'gz.msgs.Double')

    def _detect_slam_backend(self, ns):
        explicit = os.getenv('NARA_SLAM_BACKEND', '').strip().lower()
        if explicit in {'rgbd', 'rtabmap'}:
            return 'rtabmap'
        if explicit in {'lidar', 'slam_toolbox'}:
            return 'slam_toolbox'
        if hasattr(self.node, 'get_service_names_and_types'):
            try:
                services = {name for name, _ in self.node.get_service_names_and_types()}
            except Exception:
                services = set()
            if f'{ns}/rtabmap/reset' in services or f'{ns}/rtabmap/pause' in services:
                return 'rtabmap'
            if f'{ns}/slam_toolbox/reset' in services or f'{ns}/slam_toolbox/pause_new_measurements' in services:
                return 'slam_toolbox'
        return 'rtabmap'

    def _pause_slam(self, ns, backend):
        from std_srvs.srv import Empty
        if backend == 'rtabmap':
            try:
                self._call(ns + '/rtabmap/pause', Empty)
                return 'rtabmap', True
            except RuntimeError as exc:
                explicit = os.getenv('NARA_SLAM_BACKEND', '').strip().lower()
                if explicit in {'rgbd', 'rtabmap'} or 'Serviço indisponível' not in str(exc):
                    raise
                return self._pause_slam(ns, 'slam_toolbox')
        from slam_toolbox.srv import Pause
        res = self._call(ns + '/slam_toolbox/pause_new_measurements', Pause)
        if getattr(res, 'status', True) is False:
            self._call(ns + '/slam_toolbox/pause_new_measurements', Pause)
        return 'slam_toolbox', True

    def _reset_slam(self, ns, backend):
        if backend == 'rtabmap':
            from std_srvs.srv import Empty
            self._call(ns + '/rtabmap/reset', Empty)
            return
        from slam_toolbox.srv import Reset
        req = Reset.Request()
        req.pause_new_measurements = True
        res = self._call(ns + '/slam_toolbox/reset', Reset, req)
        result_code = getattr(res, 'result', None)
        if isinstance(result_code, int) and result_code != 0:
            raise RuntimeError(f'slam_toolbox não confirmou o reset (código {result_code})')

    def _resume_slam(self, ns, backend):
        if backend == 'rtabmap':
            from std_srvs.srv import Empty
            self._call(ns + '/rtabmap/resume', Empty)
            return
        from slam_toolbox.srv import Pause
        res = self._call(ns + '/slam_toolbox/pause_new_measurements', Pause)
        if getattr(res, 'status', False) is True:
            self._call(ns + '/slam_toolbox/pause_new_measurements', Pause)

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
        self._refuse_on_hardware()
        result=subprocess.run(['gz','model','-m',f'noblenara/{self.node.robot_codename}','-p'],
                              capture_output=True,text=True,timeout=7,env=self._gazebo_env())
        match=re.search(r'\[([-+\d.eE ]+)\]\s*\n\s*\[([-+\d.eE ]+)\]',result.stdout)
        if result.returncode or not match:
            raise RuntimeError('Não foi possível verificar a pose física no Gazebo após reset')
        xyz=list(map(float,match[1].split()));rpy=list(map(float,match[2].split()))
        if abs(xyz[0])>.15 or abs(xyz[1])>.15 or abs(rpy[2])>.1:
            raise RuntimeError(f'Gazebo ainda fora da origem: {xyz}, orientação {rpy}')
        self.update(physical_pose={'x':xyz[0],'y':xyz[1],'yaw':rpy[2]})

    def _run(self):
        reason = self.hardware_block_reason()
        if reason:
            with self.lock:
                self.state.update(active=False, status='blocked', detail=reason)
            with getattr(self.node, 'lock', None) or nullcontext():
                self.node.reset_in_progress = False
            return
        from std_srvs.srv import Trigger
        from nav2_msgs.srv import ClearEntireCostmap
        ns = f'/noblenara/{self.node.robot_codename}'
        slam_backend = self._detect_slam_backend(ns)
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
            slam_backend, paused = self._pause_slam(ns, slam_backend)
            self.node.mapping.begin_reset()
            self.update(status='repositioning', detail='Reposicionando a NARA na origem da sessão')
            # Keep RGB-D rendering resources and simulation time intact. Reset
            # the ROS odometry origin after repositioning, rather than changing
            # physics pose alone and leaving the map in a conflicting frame.
            self._gazebo('set_pose', f'name: "noblenara/{self.node.robot_codename}" position: {{x: 0 y: 0 z: 0.1}} orientation: {{w: 1}}', 'gz.msgs.Pose')
            time.sleep(.3)
            self._verify_gazebo_origin()
            self._reset_dynamic_fixtures()
            self._reset_occupant_arm()
            result=self._call(ns + '/reset_session_odometry', Trigger)
            if not result.success:
                raise RuntimeError(result.message)
            self._reset_slam(ns, slam_backend)
            self.node.navigation.clear_session()
            for kind in ('local', 'global'):
                self._call(f'{ns}/{kind}_costmap/clear_entirely_{kind}_costmap', ClearEntireCostmap)
            self.exploration.clear_session()
            adapter = getattr(self.node, 'manual_pull_adapter', None)
            if adapter is not None and callable(getattr(adapter, 'reset_session', None)):
                adapter.reset_session()
            else:
                pull_session = getattr(self.node, 'manual_pull_session', None)
                if pull_session is not None:
                    with getattr(pull_session, 'lock', nullcontext()):
                        pull_session.operation = None
                        pull_session.consent_token = None
                        if hasattr(pull_session, 'released_receipts'):
                            pull_session.released_receipts.clear()
                        pull = getattr(pull_session, 'pull', None)
                        if pull is not None:
                            pull.state = 'idle'
                            pull.detail = ''
                            pull.owner = None
                            pull.scene = None
            with self.node.lock:
                self.node.trajectory_points.clear()
                self.node.semantic_landmarks.clear()
                self.node.last_recorded_pos = (0, 0)
                self.node.last_vision = {}
                self.node.last_decision = {}
                self.node.mission_proposal = None
                if hasattr(self.node, '_last_odom_stamp_ns'):
                    self.node._last_odom_stamp_ns = None
            # No comando de reset há intenção de reposicionar, não de começar a andar.
            self._resume_slam(ns, slam_backend)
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
                    detail='NARA na origem da sessão. Novo mapa iniciado; clique Explorar para começar.',
                    archive=archive, slam_backend=slam_backend)
        except Exception as exc:
            self.update(status='failed', detail=str(exc)[:300])
        finally:
            self.node.stop_robot()
            self.node.mapping.end_reset()
            if paused:
                try:
                    self._resume_slam(ns, slam_backend)
                except Exception:
                    pass
            self.node.reset_in_progress = False
            self.update(active=False)
