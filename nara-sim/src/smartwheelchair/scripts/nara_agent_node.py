#!/usr/bin/env python3
# ==============================================================================
# NARA Agent Node - LangGraph + ROS 2 + Ollama (Llama 3.1 & LLaVA) + Web Dashboard
# Sistema Autônomo de Exploração, Percepção VLM e Mapeamento Semântico 3D
# IHC para Agentes Autônomos com LLMs (Pesquisa PIBIC)
# ==============================================================================
import os
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[4]))
import time
import json
import math
import base64
import threading
import requests
import uuid
import numpy as np
from rclpy.time import Time
from nara_safety import swept_collision, FOOTPRINT
from nara_rgbd_mapping import transform_matrix
from typing import TypedDict, Optional, List, Dict, Any, Literal

import rclpy
from rclpy.node import Node
from rclpy.clock import Clock, ClockType
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from geometry_msgs.msg import Twist
from std_msgs.msg import Bool, String
from sensor_msgs.msg import LaserScan, Image
from nav_msgs.msg import Odometry

import cv2
from cv_bridge import CvBridge

from pydantic import BaseModel, Field, ConfigDict
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, END
from nara_rgbd_mapping import MappingService
from nara_navigation import NavigationService
from nara_exploration import ExplorationService
from rclpy.parameter import Parameter

# Importa Ollama via langchain
try:
    from langchain_ollama import ChatOllama
except ImportError:
    ChatOllama = None

# Garante que o diretório do script esteja no sys.path para importar o servidor web
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

from nara_web_server import (
    start_web_server,
    notify_state_transition,
    notify_new_landmark,
    SHARED_STATE
)


# ==============================================================================
# Modelos de Dados Pydantic
# ==============================================================================
from backend.agent.state import AgentState, RobotAction, MapSelection

# ==============================================================================
# Nó ROS 2 da Cadeira NARA com Odometria e Sensores
# ==============================================================================
class NaraRosNode(Node):
    def __init__(self, robot_codename: str = "alfa"):
        super().__init__("nara_agent_node", parameter_overrides=[
            Parameter("use_sim_time", value=os.getenv("NARA_USE_SIM_TIME", "1") == "1")])
        self.robot_codename = robot_codename
        # Small camera/geometry operations must not fan out over every host CPU
        # and starve the sensor/authorization threads under concurrent mapping.
        cv2.setNumThreads(1)
        self.bridge = CvBridge()
        self.sensor_callbacks = MutuallyExclusiveCallbackGroup()
        
        # Tópicos
        cmd_topic = f"/noblenara/{robot_codename}/cmd_vel/raw"
        scan_topic = f"/noblenara/{robot_codename}/scan"
        camera_topic = f"/noblenara/{robot_codename}/camera_link/image"
        odom_topic = f"/noblenara/{robot_codename}/odom"
        
        self.cmd_pub = self.create_publisher(Twist, cmd_topic, 1)
        self.lease_pub=self.create_publisher(String,f"/noblenara/{robot_codename}/safety/lease",1)
        self.safety_bridge_status="waiting"
        self.safety_bridge_time=0.
        self.create_subscription(String,f"/noblenara/{robot_codename}/safety/status",self._bridge_status,1,callback_group=self.sensor_callbacks)
        self.scan_sub = self.create_subscription(LaserScan, scan_topic, self.scan_callback, 1,callback_group=self.sensor_callbacks)
        self.camera_sub = self.create_subscription(Image, camera_topic, self.camera_callback, 10)
        self.odom_sub = self.create_subscription(Odometry, odom_topic, self.odom_callback, 1,callback_group=self.sensor_callbacks)
        self.odom_received=0.
        self.motion_progress={'status':'idle','requested_m':None,'traveled_m':0.}
        
        # Estado interno do hardware
        self.lock = threading.RLock()
        self.frontal_distance: float = 999.0
        self.left_distance: float = 999.0
        self.right_distance: float = 999.0
        self.raw_ranges: List[float] = []
        
        self.current_x: float = 0.0
        self.current_y: float = 0.0
        self.current_yaw: float = 0.0
        self.current_linear_speed: float = 0.0
        self.current_angular_speed: float = 0.0
        self.last_recorded_pos = (0.0, 0.0)
        self.last_landmark_pos = (0.0, 0.0)
        
        self.latest_cv_frame = None
        self.latest_jpeg_bytes: Optional[bytes] = None
        self.camera_frame_seq: int = 0
        self.last_camera_time = 0.0
        self.last_vision = {}
        self.last_decision = {}
        self.mission_proposal = None
        self.safety_reason = "Parada inicial"
        self.obstacle_points = {"front": [], "rear": []}
        self.scan_times = {"front": 0.0, "rear": 0.0}
        self.safety_rays = {}
        self.manual_command = Twist()
        
        # Mapeamento e Trajetória
        self.trajectory_points: List[Dict[str, float]] = []
        self.semantic_landmarks: List[Dict[str, Any]] = []
        
        # Flag de interrupção
        self.stop_requested = True  # Reinício exige liberação explícita; nunca retoma missão antiga.
        self.reset_in_progress = False
        self.map_backup_in_progress = False
        # Fresh process must invalidate old HTTP/DDS commands, even when the
        # independent safety bridge remains alive across a gateway restart.
        self.motion_epoch = time.monotonic_ns()//1000
        self.last_scan_time = 0.0
        self.last_command_time = 0.0
        self.mapping = MappingService(self)
        self.navigation = NavigationService(self)
        self.rear_sub = self.create_subscription(LaserScan, f"/noblenara/{robot_codename}/scan_rear",
                                                 lambda msg: self.update_safety_scan(msg, "rear"), 1,callback_group=self.sensor_callbacks)
        # Wall-clock lease must not wait for simulation time or image callbacks.
        self.safety_callbacks = MutuallyExclusiveCallbackGroup()
        self.create_timer(1.0 / 30.0, self.safety_tick,
                          clock=Clock(clock_type=ClockType.STEADY_TIME),
                          callback_group=self.safety_callbacks)
        self.lease_shutdown=threading.Event()
        self.lease_thread=threading.Thread(target=self._lease_loop,name='nara-motion-lease',daemon=True)
        self.lease_thread.start()
        
        self.get_logger().info(f"NaraRosNode inicializado para [{robot_codename}]")
        self.get_logger().info(f"Tópicos conectados: {cmd_topic}, {scan_topic}, {camera_topic}, {odom_topic}")

    def _sector_min(self, ranges, start_idx, end_idx, r_min, r_max):
        valid = [r for r in ranges[start_idx:end_idx] if r_min < r < r_max]
        return min(valid) if valid else 999.0

    def update_safety_scan(self, msg, side="front"):
        try:
            matrix = transform_matrix(self.mapping.tf.lookup_transform(
                f"noblenara/{self.robot_codename}/robot_footprint", msg.header.frame_id, Time()))
            values = np.array(msg.ranges)
            usable = ((np.isfinite(values) & (values >= msg.range_min) & (values <= msg.range_max))
                      | np.isposinf(values))
            if not len(values) or np.count_nonzero(usable)/len(values) < .8:
                return  # Invalid scans cannot refresh the watchdog.
            valid = np.isfinite(values) & (values >= msg.range_min) & (values < min(6, msg.range_max))
            angles = msg.angle_min + np.arange(len(values))*msg.angle_increment
            xyz = np.column_stack((values[valid]*np.cos(angles[valid]),
                                   values[valid]*np.sin(angles[valid]), np.zeros(np.count_nonzero(valid))))
            points = (xyz @ matrix[:3, :3].T + matrix[:3, 3])[:, :2]
            xmin,xmax,ymin,ymax=FOOTPRINT
            # Remove returns on the robot itself, never on external objects.
            own=(points[:,0]>=xmin)&(points[:,0]<=xmax)&(points[:,1]>=ymin)&(points[:,1]<=ymax)
            distances=np.minimum(np.where(np.isposinf(values), msg.range_max, values), 4.0)
            endpoints=np.column_stack((distances[usable]*np.cos(angles[usable]),
                                       distances[usable]*np.sin(angles[usable]), np.zeros(np.count_nonzero(usable))))
            endpoints=(endpoints @ matrix[:3,:3].T+matrix[:3,3])[:,:2]
            hits=np.isfinite(values[usable]) & (values[usable] < 4.0)
            self_hit=hits & (endpoints[:,0]>=xmin)&(endpoints[:,0]<=xmax)&(endpoints[:,1]>=ymin)&(endpoints[:,1]<=ymax)
            with self.lock:
                self.obstacle_points[side] = points[~own].tolist()
                self.safety_rays[side]={'origin':matrix[:2,3].tolist(),
                                       'ends':endpoints[~self_hit].tolist(),'hits':hits[~self_hit].tolist()}
                self.scan_times[side] = time.monotonic()
        except Exception:
            pass  # Missing TF expires the watchdog, not an approval to move.

    def guarded_command(self, command):
        if command.linear.x == 0 and command.angular.z == 0:
            return Twist()
        with self.lock:
            stopped=self.stop_requested or self.reset_in_progress or self.map_backup_in_progress
            scan_times=dict(self.scan_times)
            points=self.obstacle_points['front']+self.obstacle_points['rear']
        now=time.monotonic()
        required=["front", "rear"] if command.linear.x < 0 or command.angular.z else ["front"]
        if stopped:
            self.safety_reason="Parada travada"
        elif any(now-scan_times[side]>.5 for side in required):
            self.safety_reason="Sensor/TF de segurança ausente ou desatualizado"
        elif swept_collision(points,command.linear.x, command.angular.z):
            self.safety_reason="Obstáculo no volume previsto da cadeira"
        else:
            self.safety_reason="Comando autorizado pelos sensores"
            return command
        return Twist()

    def scan_callback(self, msg: LaserScan):
        self.update_safety_scan(msg)
        with self.lock:
            self.raw_ranges = list(msg.ranges)
            self.last_scan_time = time.monotonic()
            def sector(center):
                values = []
                for i, r in enumerate(msg.ranges):
                    angle = msg.angle_min + i * msg.angle_increment - center
                    if abs(math.atan2(math.sin(angle), math.cos(angle))) <= math.radians(25):
                        if math.isfinite(r) and msg.range_min <= r <= msg.range_max:
                            values.append(r)
                        elif r == math.inf:
                            values.append(msg.range_max)
                return min(values) if values else 0.0
            self.frontal_distance = sector(0)
            self.left_distance = sector(math.pi / 2)
            self.right_distance = sector(-math.pi / 2)

    def _bridge_status(self,msg):
        self.safety_bridge_status=msg.data;self.safety_bridge_time=time.monotonic()

    def safety_tick(self):
        with self.lock:
            self.navigation.check_timeout()
            if self.navigation.active:
                return  # Nav2 -> raw -> Collision Monitor -> independent Safety Bridge
            elif time.monotonic()-self.last_command_time <= .3:
                command = self.manual_command
            else:
                command = Twist()
            epoch=self.motion_epoch;command_time=self.last_command_time
        safe=self.guarded_command(command)
        with self.lock:
            if epoch!=self.motion_epoch or command_time!=self.last_command_time:return
            if self.stop_requested or self.navigation.active:safe=Twist()
            self.cmd_pub.publish(safe)

    def _lease_loop(self):
        # Authorization is independent from ROS callback scheduling. The final
        # writer still checks its own scans and command freshness before moving.
        while not self.lease_shutdown.wait(.05):
            try:
                with self.lock:
                    self.lease_pub.publish(String(data=json.dumps({
                        'enabled':not self.stop_requested and not self.reset_in_progress and not self.map_backup_in_progress,
                        'epoch':self.motion_epoch})))
            except Exception:
                if not rclpy.ok():return
                raise

    def destroy_node(self):
        self.lease_shutdown.set()
        self.lease_thread.join(timeout=1)
        return super().destroy_node()

    def camera_callback(self, msg: Image):
        try:
            cv_img = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
            ret, buf = cv2.imencode(".jpg", cv_img, [cv2.IMWRITE_JPEG_QUALITY, 70])
            with self.lock:
                self.latest_cv_frame = cv_img
                if ret:
                    self.latest_jpeg_bytes = buf.tobytes()
                    self.camera_frame_seq += 1
                    self.last_camera_time = time.monotonic()
        except Exception as e:
            self.get_logger().warn(f"Erro no frame da câmera: {e}")

    def get_latest_frame_b64(self, width: int = 640, height: int = 480, quality: int = 75) -> Optional[str]:
        with self.lock:
            if self.latest_cv_frame is None:
                return None
            frame = self.latest_cv_frame.copy()
        try:
            if frame.shape[1] != width or frame.shape[0] != height:
                frame = cv2.resize(frame, (width, height))
            _, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
            return base64.b64encode(buffer).decode("utf-8")
        except Exception as e:
            self.get_logger().warn(f"Erro ao codificar frame para base64: {e}")
            return None

    @property
    def latest_frame_b64(self) -> Optional[str]:
        return self.get_latest_frame_b64()

    def odom_callback(self, msg: Odometry):
        with self.lock:
            self.odom_received=time.monotonic()
            x = msg.pose.pose.position.x
            y = msg.pose.pose.position.y
            q = msg.pose.pose.orientation
            siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
            cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
            yaw = math.atan2(siny_cosp, cosy_cosp)
            
            self.current_x = x
            self.current_y = y
            self.current_yaw = yaw
            self.current_linear_speed = msg.twist.twist.linear.x
            self.current_angular_speed = msg.twist.twist.angular.z
            
            # Registra ponto de trajetória se deslocou pelo menos 0.20m
            dist = math.hypot(x - self.last_recorded_pos[0], y - self.last_recorded_pos[1])
            if dist >= 0.20 or not self.trajectory_points:
                self.last_recorded_pos = (x, y)
                self.trajectory_points.append({
                    "x": round(x, 3),
                    "y": round(y, 3),
                    "yaw": round(yaw, 3),
                    "t": round(time.time(), 1)
                })

    def publish_twist(self, linear_x: float, angular_z: float, expected_epoch=None):
        with self.lock:
            if expected_epoch is not None and expected_epoch!=self.motion_epoch:return False
            if self.navigation.active:
                return False
            twist = Twist()
            if not all(math.isfinite(v) for v in (linear_x, angular_z)):
                self.manual_command=twist
                self.cmd_pub.publish(twist)
                return False
            # ROS's native serializer requires built-in floats even for zero.
            # Skills/recovery may pass integer 0; do not let it reach Vector3.
            twist.linear.x=float(max(-.25,min(.35,linear_x)))
            twist.angular.z=float(max(-.5,min(.5,angular_z)))
            self.last_command_time=time.monotonic()
            self.manual_command=twist
            epoch=self.motion_epoch
        safe=self.guarded_command(twist)
        with self.lock:
            if epoch!=self.motion_epoch or self.manual_command is not twist:return False
            if self.stop_requested or self.navigation.active:safe=Twist()
            self.cmd_pub.publish(safe)
            return (not (linear_x or angular_z)) or bool(safe.linear.x or safe.angular.z)

    def stop_robot(self):
        with self.lock:
            self.stop_requested = True
            self.lease_pub.publish(String(data=json.dumps({'enabled':False,'epoch':self.motion_epoch})))
            self.safety_reason = "Parada travada"
            self.motion_epoch += 1
            if hasattr(self, "exploration"):
                self.exploration.cancel_event.set()
            self.manual_command = Twist()
            self.mission_proposal = None
            self.cmd_pub.publish(Twist())
            self.navigation.cancel()

    def resume_robot(self):
        with self.lock:
            if getattr(self, 'reset_in_progress', False) or getattr(self,'map_backup_in_progress',False) or time.monotonic() - self.last_scan_time > .5 or self.navigation.active:
                return False
            if time.monotonic()-self.safety_bridge_time>.5:return False
            self.stop_requested = False
            self.motion_epoch+=1
            self.lease_pub.publish(String(data=json.dumps({'enabled':True,'epoch':self.motion_epoch})))
            self.safety_reason = "Controle liberado; sensores serão reavaliados a cada comando"
            return True

    def execute_motion(self, linear_x: float, angular_z: float, duration: float,
                       distance_m: Optional[float] = None, expected_epoch=None):
        with self.lock:
            epoch = self.motion_epoch
            if expected_epoch is not None and epoch != expected_epoch:
                return False, "Comando anterior à parada descartado."
            start_x, start_y, start_yaw = self.current_x, self.current_y, self.current_yaw
        if distance_m is not None:
            distance_m = float(distance_m)
            if not math.isfinite(distance_m) or distance_m < 0 or distance_m > 10:
                return False, "Distância rejeitada pelo limite do controlador (0 a 10 m)."
            if distance_m == 0:
                self.publish_twist(0.0, 0.0)
                return True, "Movimento concluído: 0,00 m de 0,00 m."
        rate = 10
        # Giros continuam sendo temporizados. Movimentos lineares com uma
        # distância explícita encerram pela odometria, nunca pelo tempo.
        # O valor publicado é um limite de velocidade; a dinâmica simulada
        # pode entregar menos velocidade por ciclo. Use uma expectativa
        # conservadora de 0,08 m/s e margem de 15 s para que a meta de 4 m
        # não seja encerrada na metade por um timeout de 24 s.
        timeout = max(float(duration), distance_m / .08 + 15.0) if distance_m is not None else float(duration)
        steps = max(1, int(timeout * rate))
        interval = 1.0 / rate
        travelled = 0.0
        waiting_since=None
        last_progress=time.monotonic();last_distance=0.
        self.motion_progress={'status':'running','requested_m':distance_m,'traveled_m':0.}
        def finish(ok, message):
            self.publish_twist(0.,0.)
            self.last_decision['traveled_distance_m']=round(travelled,3)
            self.motion_progress.update(status='completed' if ok else 'interrupted',traveled_m=round(travelled,3),detail=message)
            return ok,message
        for _ in range(steps):
            if self.stop_requested or epoch != self.motion_epoch:
                return finish(False, f"Movimento cancelado pela parada após {travelled:.2f} m de {distance_m if distance_m is not None else 0:.2f} m.")
            with self.lock:
                dist = self.frontal_distance
                dx = self.current_x - start_x
                dy = self.current_y - start_y
                yaw0 = start_yaw
            # Projeção no eixo inicial evita contar uma rotação ou um desvio
            # lateral como se fosse avanço solicitado.
            signed_progress = dx * math.cos(yaw0) + dy * math.sin(yaw0)
            travelled = max(0.0, signed_progress if linear_x >= 0 else -signed_progress)
            self.motion_progress['traveled_m']=round(travelled,3)
            now=time.monotonic()
            if travelled-last_distance>.02:last_progress=now;last_distance=travelled
            required=('front','rear') if linear_x<0 or angular_z else ('front',)
            stale=(now-self.odom_received>.5 or any(now-self.scan_times[k]>.5 for k in required))
            if stale:
                self.publish_twist(0.,0.)
                waiting_since=waiting_since or now
                self.motion_progress.update(status='waiting_sensors',detail='Parado aguardando odometria e sensores recentes')
                if now-waiting_since>5:
                    return finish(False,f'Sensores indisponíveis por 5 s; avancei {travelled:.2f} m de {distance_m or 0:.2f} m.')
                time.sleep(interval);continue
            waiting_since=None
            self.motion_progress.update(status='running',detail='Executando a distância solicitada')
            if self.safety_bridge_status=='estop':
                return finish(False,f'Ponte de segurança interrompeu o movimento após {travelled:.2f} m: {self.safety_bridge_status}. Libere o controle para uma nova missão.')
            if now-self.safety_bridge_time>.5 or self.safety_bridge_status in {'gateway_watchdog','recovering_link','sensor_watchdog'}:
                self.motion_progress.update(status='waiting_control',detail='Ponte mantém os motores parados até comunicação e sensores estabilizarem')
            if distance_m is not None and now-last_progress>10:
                return finish(False,f'Sem progresso por 10 s; avancei {travelled:.2f} m de {distance_m:.2f} m. Verifique a passagem e o estado do controlador.')
            if distance_m is not None and travelled >= distance_m:
                return finish(True, f"Movimento concluído: {travelled:.2f} m de {distance_m:.2f} m.")
            # Trava reflexiva de frenagem de emergência
            if linear_x > 0.0 and dist < 0.80:
                self.get_logger().warn(f"Obstáculo próximo a {dist:.2f}m! Parando.")
                self.stop_robot()
                return finish(False, f"Frenagem automática ativada (obstáculo a {dist:.2f}m); avanço medido {travelled:.2f} m de {distance_m or 0:.2f} m.")
                
            if not self.publish_twist(linear_x, angular_z):
                reason=self.safety_reason
                self.stop_robot()
                return finish(False, f"Movimento interrompido após {travelled:.2f} m de {distance_m or 0:.2f} m: {reason}")
            time.sleep(interval)
        self.publish_twist(0.0, 0.0)
        self.last_decision["traveled_distance_m"] = round(travelled, 3)
        if distance_m is not None:
            return finish(False, f"Tempo limite atingido: percorri {travelled:.2f} m de {distance_m:.2f} m.")
        return finish(True, "Movimento temporizado concluído.")


# ==============================================================================
# Orquestrador LangGraph com Ollama + Servidor Web Integrado
# ==============================================================================
from backend.agent.graph import NaraAgentSystem

# ==============================================================================
# Execução Principal (CLI Interativo + Web Server)
# ==============================================================================
def main():
    rclpy.init()
    robot_name = sys.argv[1] if len(sys.argv) > 1 else "alfa"
    
    ros_node = NaraRosNode(robot_codename=robot_name)
    
    def spin_ros():
        executor = MultiThreadedExecutor(num_threads=3)
        executor.add_node(ros_node)
        try:
            executor.spin()
        except Exception as exc:
            ros_node.get_logger().error(f'ROS executor stopped: {exc}')
        finally:
            executor.shutdown()
            
    spin_thread = threading.Thread(target=spin_ros, daemon=True)
    spin_thread.start()
    
    from backend.people import PEOPLE
    PEOPLE.start(ros_node)
    agent_system = NaraAgentSystem(ros_node)
    
    # Inicia o Servidor Web com Dashboard em Tempo Real (Three.js 3D + LangGraph Visualizer)
    start_web_server(ros_node, agent_system, host="0.0.0.0", port=8000)
    
    print("\n" + "=" * 70)
    print("🤖 NOBLENARA AGENT PLATFORM - LangGraph + ROS 2 + VLM + 3D Dashboard")
    print("=" * 70)
    print(f"📊 Dashboard Web em Tempo Real: http://localhost:8000")
    print("Comandos suportados (no CLI ou via Chat Web):")
    print("  - Movimento básico: 'ande para frente', 'vire à esquerda', 'pare'")
    print("  - Percepção Visual: 'o que você está vendo?', 'descreva o ambiente'")
    print("  - Mapeamento Autônomo: 'explore o museu', 'inicie o mapeamento'")
    print("  - Mapa Semântico 3D: 'gere o mapa 3D', 'exporte o mapa'")
    print("  - Sair: 'sair' ou 'exit'")
    print("=" * 70 + "\n")
    
    try:
        if sys.stdin.isatty():
            while rclpy.ok():
                try:
                    user_text = input("\n👤 Você > ").strip()
                except (EOFError, KeyboardInterrupt):
                    break
                    
                if not user_text:
                    continue
                if user_text.lower() in ["sair", "exit", "quit"]:
                    break
                    
                print("⏳ Processando com LangGraph...")
                resposta = agent_system.process_command(user_text)
                print(f"\n🤖 NARA > {resposta}")
        else:
            # Modo background / servidor headless: mantém o nó vivo atendendo ao servidor Web
            print("🚀 Modo servidor web ativo. Escutando em http://localhost:8000 (Ctrl+C para encerrar)")
            while rclpy.ok():
                time.sleep(1.0)
            
    except KeyboardInterrupt:
        pass
    finally:
        print("\nEncerrando Nara Agent Node...")
        try:
            ros_node.stop_robot()
            ros_node.mapping.close()
        except Exception:
            pass


if __name__ == "__main__":
    main()
