"""Authenticated door-device access; installation metadata has no map coordinates."""
import asyncio,json,math,os,tempfile,threading,time
from pathlib import Path
from typing import Any
from fastapi import APIRouter,Depends,HTTPException,Request
from pydantic import BaseModel,ConfigDict,Field,SecretStr,ValidationError
from backend.auth import admin,session
from core.door_access import DoorAccess,DoorDevice

router=APIRouter();NODE=lambda:None;RUNTIME=None;LOCK=threading.RLock()


class AccessRequest(BaseModel):
    model_config=ConfigDict(extra='forbid',strict=True)
    device_id:str=Field(min_length=1,max_length=48)
    observation_id:str=Field(min_length=1,max_length=80)
    password:SecretStr|None=None


class PasswordRequest(BaseModel):
    model_config=ConfigDict(extra='forbid',strict=True)
    device_id:str=Field(min_length=1,max_length=48)
    password:SecretStr


class BindingRequest(BaseModel):
    model_config=ConfigDict(extra='forbid',strict=True)
    device_id:str=Field(min_length=1,max_length=48)
    observation_id:str=Field(min_length=1,max_length=80)


class PortalBindingRequest(BaseModel):
    model_config=ConfigDict(extra='forbid',strict=True)
    device_id:str=Field(min_length=1,max_length=48)
    portal_id:str=Field(min_length=1,max_length=80)


async def payload(request,schema):
    # Parse inside the endpoint so validation errors NEVER echo a submitted PIN
    # as FastAPI's default 422 input field. No request body enters chat/logs.
    try:
        raw=await request.body()
        if len(raw)>4096:raise ValueError()
        return schema.model_validate_json(raw)
    except (ValidationError,ValueError,TypeError):raise HTTPException(400,'Dados de acesso inválidos')


def configure(provider):
    global NODE,RUNTIME
    with LOCK:
        previous=RUNTIME
        NODE=provider;RUNTIME=None
    if previous is not None:
        previous.close()


def close_runtime():
    global RUNTIME
    with LOCK:
        current=RUNTIME
        RUNTIME=None
    if current is not None:
        current.close()


def runtime():
    global RUNTIME
    with LOCK:
        if RUNTIME is None:
            node=NODE()
            if node is None:raise HTTPException(503,'Robô desconectado')
            RUNTIME=DoorRuntime(node,os.getenv('NARA_DOOR_DEVICES_FILE',''))
        return RUNTIME


def bound_device_runtime(node):
    """Use the gateway's device registry only for the same robot instance."""
    with LOCK:
        return RUNTIME if RUNTIME is not None and RUNTIME.node is node else None


def _node_shadow_mode(node):
    profile=getattr(node,'runtime_profile',None)
    raw=getattr(profile,'shadow_mode',None) if profile is not None else None
    if isinstance(raw,bool):return raw
    return os.getenv('NARA_SHADOW_MODE','').strip().lower() in {'1','true','yes','on'}


def _build_mqtt_doors(node):
    """Optional MQTT smart-door adapter; None unless NARA_MQTT_DOORS_BROKER is configured."""
    if not os.getenv('NARA_MQTT_DOORS_BROKER','').strip():return None
    try:
        from backend.mqtt_doors import MqttDoorAdapter
        adapter=MqttDoorAdapter.from_env(
            shadow_mode=_node_shadow_mode(node),
            shadow_check=lambda n=node:_node_shadow_mode(n),
        )
        if adapter is not None:adapter.start()
        return adapter
    except Exception:
        return None


def _base_stationary_for_door(node):
    lin = getattr(node, 'current_linear_speed', float('nan'))
    ang = getattr(node, 'current_angular_speed', float('nan'))
    return (
        isinstance(lin, (int, float)) and not isinstance(lin, bool) and math.isfinite(lin)
        and isinstance(ang, (int, float)) and not isinstance(ang, bool) and math.isfinite(ang)
        and abs(lin) <= .02 and abs(ang) <= .03
    )


def private_json(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fd,name=tempfile.mkstemp(prefix=path.name+'.',dir=path.parent)
    try:
        os.chmod(name,0o600)
        with os.fdopen(fd,'w') as out:
            json.dump(data,out,ensure_ascii=False)
            out.flush()
            os.fsync(out.fileno())
        Path(name).replace(path)
    finally:
        if Path(name).exists():Path(name).unlink()


_DEVICE_META_KEYS = ('map_pose', 'room_label', 'max_distance_m', 'max_bearing_deg')
DEFAULT_DEVICE_MAX_DISTANCE_M = 3.0
DEFAULT_DEVICE_MAX_BEARING_DEG = 75.0


def _extract_device_metadata(raw_device: dict) -> tuple[dict, dict]:
    """Split optional physical installation metadata from core DoorDevice schema fields."""
    core = dict(raw_device)
    meta: dict[str, Any] = {}
    room_label = core.pop('room_label', None)
    if isinstance(room_label, str) and room_label.strip():
        meta['room_label'] = room_label.strip()[:120]
    raw_pose = core.pop('map_pose', None)
    if isinstance(raw_pose, dict):
        px, py = raw_pose.get('x'), raw_pose.get('y')
        if (
            isinstance(px, (int, float)) and not isinstance(px, bool) and math.isfinite(px)
            and isinstance(py, (int, float)) and not isinstance(py, bool) and math.isfinite(py)
        ):
            meta['map_pose'] = {'x': float(px), 'y': float(py)}
    max_d = core.pop('max_distance_m', None)
    if isinstance(max_d, (int, float)) and not isinstance(max_d, bool) and math.isfinite(max_d) and 0.5 <= float(max_d) <= 15.0:
        meta['max_distance_m'] = float(max_d)
    max_b = core.pop('max_bearing_deg', None)
    if isinstance(max_b, (int, float)) and not isinstance(max_b, bool) and math.isfinite(max_b) and 15.0 <= float(max_b) <= 180.0:
        meta['max_bearing_deg'] = float(max_b)
    return core, meta


class DoorRuntime:
    def __init__(self,node,config_path):
        self.node=node;self.path=Path(config_path) if config_path else None
        self.bindings={};self.portal_bindings={};self.publishers={};self.subscriptions=[];self.lock=threading.RLock()
        self.device_metadata: dict[str, dict[str, Any]] = {}
        self.feedback_node=node
        self.feedback_executor=None
        self.feedback_running=True
        self.mqtt_doors=_build_mqtt_doors(node)
        devices=[]
        if self.path:
            data=json.loads(self.path.read_text())
            for raw_dev in data['devices']:
                core_dev, meta = _extract_device_metadata(raw_dev)
                parsed_dev = DoorDevice.model_validate(core_dev)
                devices.append(parsed_dev)
                if meta:
                    self.device_metadata[parsed_dev.id] = meta
            if len(devices)>32:raise ValueError('Too many door devices')
            self.bindings=data.get('bindings',{})
        self.access=DoorAccess(devices,self.command,self.resolve,continuity=self.continuity,feedback_valid=self.feedback_fresh)
        if devices:
            from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
            from rclpy.node import Node
            from rclpy.parameter import Parameter
            from std_msgs.msg import Float64
            from sensor_msgs.msg import JointState
            resolve_topic=lambda topic:topic
            if isinstance(node,Node):
                # Use a separate executor for both the state samples and /clock.
                # Callback groups on the gateway still share its worker pool.
                sim_time=node.get_parameter('use_sim_time').value
                resolve_topic=node.resolve_topic_name
                clock_topic=resolve_topic('/clock')
                remaps=[] if clock_topic=='/clock' else ['--ros-args','-r',f'/clock:={clock_topic}']
                self.feedback_node=Node(node.get_name()+'_door_feedback',namespace=node.get_namespace(),
                    context=node.context,cli_args=remaps,use_global_arguments=False,enable_rosout=False,
                    parameter_overrides=[Parameter('use_sim_time',value=sim_time)])
                self.feedback_executor=SingleThreadedExecutor(context=node.context)
                self.feedback_executor.add_node(self.feedback_node)
            shadow_at_init=_node_shadow_mode(node)
            for device in devices:
                if not shadow_at_init:
                    self.publishers[device.id]=node.create_publisher(Float64,device.target_topic,1)
                self.subscriptions.append(self.feedback_node.create_subscription(JointState,resolve_topic(device.feedback_topic),
                    lambda msg,d=device:self.feedback(d,msg),1))
            self.timer=node.create_timer(.1,self.access.tick)
            if self.feedback_executor is not None:
                def spin_feedback():
                    try:
                        self.feedback_executor.spin()
                    except ExternalShutdownException:
                        pass
                    finally:
                        self.feedback_running=False
                self.feedback_thread=threading.Thread(target=spin_feedback,name='nara-door-feedback',daemon=True)
                self.feedback_thread.start()

    def close(self):
        mqtt_doors=getattr(self,'mqtt_doors',None)
        if mqtt_doors is not None:
            try:mqtt_doors.close()
            except Exception:pass
        with self.lock:
            self.feedback_running=False
            executor=self.feedback_executor
            self.feedback_executor=None
            thread=getattr(self,'feedback_thread',None)
            feedback_node=self.feedback_node
        if executor is not None:
            executor.shutdown()
            if thread is not None:
                thread.join(timeout=3.0)
            feedback_node.destroy_node()

    def command(self,device_id,value):
        if _node_shadow_mode(self.node):
            raise ValueError('[MODO SOMBRA] Comandos de porta estão desativados em modo somente leitura')
        pub=self.publishers.get(device_id)
        if pub is None:
            raise ValueError('Publicador de porta indisponível em modo somente leitura')
        from std_msgs.msg import Float64
        pub.publish(Float64(data=float(value)))

    def feedback(self,device,msg):
        received_at=time.monotonic()
        positions={}
        for joint_name in device.joint_names:
            if joint_name not in msg.name:return
            index=msg.name.index(joint_name)
            if index>=len(msg.position) or isinstance(msg.position[index],bool) or not math.isfinite(msg.position[index]):return
            positions[joint_name]=float(msg.position[index])
        try:
            stamp=msg.header.stamp
            if stamp.sec<0 or not 0<=stamp.nanosec<1_000_000_000:return
            source_ns=stamp.sec*1_000_000_000+stamp.nanosec
            now_ns=self.feedback_node.get_clock().now().nanoseconds
        except (AttributeError,TypeError,ValueError,OverflowError):return
        if source_ns<=0 or not 0<=now_ns-source_ns<=500_000_000:return
        # A delayed, duplicated, or reordered DDS sample must not refresh the
        # status, including while an opening operation is in progress.
        with self.access.lock:
            if not self.feedback_running:return
            previous=self.access.feedback.get(device.id)
            previous_ns=previous.get('source_stamp_ns') if previous else None
            if isinstance(previous_ns,int) and source_ns<=previous_ns:return
            self.access.observe(device.id,positions,source_stamp_ns=source_ns,received_at=received_at)

    def feedback_fresh(self,device_id,feedback):
        # Check again at use, since ROS time may advance faster than monotonic
        # time or jump after a message is received. An absent clock fails closed.
        source_ns=feedback.get('source_stamp_ns')
        if not self.feedback_running or not isinstance(source_ns,int) or source_ns<=0:return False
        age=self.feedback_node.get_clock().now().nanoseconds-source_ns
        return 0<=age<=500_000_000

    def observation(self,identifier):
        node=self.node;mapping=node.mapping
        with mapping.lock:
            if mapping.suspended or mapping.persistence_status.get('localization')=='awaiting_slam_relocalization':return None
            poses=dict(mapping.slam_poses);map_id=mapping.store.manifest['map_id'];generation=mapping.generation
            with mapping.memory.lock:pose=mapping.memory.latest_pose
        doors=mapping.closed_doors.snapshot(poses)
        door=next((d for d in doors if d['id']==identifier and d.get('source')!='rgbd_blocking_surface'
                   and d.get('age_s') is not None and d['age_s']<20),None)
        if door is None or pose is None:return None
        old=door['capture_pose'];angle=math.atan2(math.sin(old['yaw']-pose[2]),math.cos(old['yaw']-pose[2]))
        if math.hypot(old['x']-pose[0],old['y']-pose[1])>.5 or abs(angle)>.4:return None
        with node.lock:
            if not node.stop_requested or node.navigation.active or not _base_stationary_for_door(node) or getattr(node,'reset_in_progress',False):return None
            scene={'map_id':map_id,'generation':generation,'epoch':node.motion_epoch}
        return door,scene

    def _robot_map_pose(self) -> tuple[float, float, float] | None:
        """Read current localized wheelchair pose in map frame for proximity/frustum validation."""
        mapping = getattr(self.node, 'mapping', None)
        if mapping is not None:
            memory = getattr(mapping, 'memory', None)
            if memory is not None:
                raw_pose = getattr(memory, 'latest_pose', None)
                if (
                    isinstance(raw_pose, (list, tuple))
                    and len(raw_pose) >= 3
                    and all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in raw_pose[:3])
                ):
                    return (float(raw_pose[0]), float(raw_pose[1]), float(raw_pose[2]))
            try:
                snap = mapping.snapshot(0)
                raw_pose = (snap.get('semantic_memory') or {}).get('last_visit_pose') if isinstance(snap, dict) else None
                if (
                    isinstance(raw_pose, (list, tuple))
                    and len(raw_pose) >= 3
                    and all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in raw_pose[:3])
                ):
                    return (float(raw_pose[0]), float(raw_pose[1]), float(raw_pose[2]))
            except Exception:
                pass
        rx = getattr(self.node, 'current_x', None)
        ry = getattr(self.node, 'current_y', None)
        ryaw = getattr(self.node, 'current_yaw', None)
        if all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in (rx, ry, ryaw)):
            return (float(rx), float(ry), float(ryaw))
        return None

    def _device_proximity_check(
        self,
        device_id: str,
        *,
        target_xy: tuple[float, float] | None = None,
    ) -> dict[str, Any]:
        """Verify physical proximity (<= 3.0 m) & facing frustum (|dyaw| <= 75 deg) when map_pose is configured."""
        meta = dict(self.device_metadata.get(device_id) or {})
        room_label = meta.get('room_label')
        map_pose = meta.get('map_pose')
        if not isinstance(map_pose, dict):
            return {
                'enforced': False,
                'ok': True,
                'distance_m': None,
                'bearing_error_deg': None,
                'room_label': room_label,
                'map_pose': None,
                'reason': '',
            }
        dx, dy = float(map_pose['x']), float(map_pose['y'])
        max_dist = float(meta.get('max_distance_m', DEFAULT_DEVICE_MAX_DISTANCE_M))
        max_bearing = float(meta.get('max_bearing_deg', DEFAULT_DEVICE_MAX_BEARING_DEG))
        with self.access.lock:
            dev_obj = self.access.devices.get(device_id)
            dev_name = dev_obj.name if dev_obj is not None else device_id
        room_part = f'{room_label}, ' if room_label else ''
        robot_pose = self._robot_map_pose()
        portal_dist = (
            math.hypot(float(target_xy[0]) - dx, float(target_xy[1]) - dy)
            if (target_xy is not None and all(isinstance(v, (int, float)) and math.isfinite(v) for v in target_xy))
            else None
        )
        robot_dist = (
            math.hypot(robot_pose[0] - dx, robot_pose[1] - dy)
            if robot_pose is not None
            else None
        )
        bearing_err_deg = None
        if robot_pose is not None and robot_dist is not None and robot_dist > 1e-3:
            bearing_to_dev = math.atan2(dy - robot_pose[1], dx - robot_pose[0])
            bearing_err_deg = abs(math.degrees(math.atan2(
                math.sin(bearing_to_dev - robot_pose[2]),
                math.cos(bearing_to_dev - robot_pose[2]),
            )))
        report_dist = portal_dist if (portal_dist is not None and (robot_dist is None or portal_dist > max_dist)) else robot_dist
        if robot_pose is None and target_xy is None:
            return {
                'enforced': True,
                'ok': False,
                'distance_m': None,
                'bearing_error_deg': None,
                'room_label': room_label,
                'map_pose': map_pose,
                'reason': f"Posição localizada indisponível para confirmar proximidade com o atuador '{dev_name}'.",
            }
        if portal_dist is not None and portal_dist > max_dist:
            return {
                'enforced': True,
                'ok': False,
                'distance_m': round(portal_dist, 2),
                'bearing_error_deg': round(bearing_err_deg, 1) if bearing_err_deg is not None else None,
                'room_label': room_label,
                'map_pose': map_pose,
                'reason': (
                    f"Esta porta não corresponde ao atuador '{dev_name}' "
                    f"({room_part}a ~{portal_dist:.1f} m) e parece ser manual ou pertencer a outro acesso. "
                    "Aproxime-se da porta correta antes de autorizar."
                ),
            }
        if robot_dist is not None and robot_dist > max_dist:
            return {
                'enforced': True,
                'ok': False,
                'distance_m': round(robot_dist, 2),
                'bearing_error_deg': round(bearing_err_deg, 1) if bearing_err_deg is not None else None,
                'room_label': room_label,
                'map_pose': map_pose,
                'reason': (
                    f"Esta porta não corresponde ao atuador '{dev_name}' "
                    f"({room_part}a ~{robot_dist:.1f} m) e parece ser manual ou pertencer a outro acesso. "
                    "Aproxime-se da porta correta antes de autorizar."
                ),
            }
        if bearing_err_deg is not None and bearing_err_deg > max_bearing:
            return {
                'enforced': True,
                'ok': False,
                'distance_m': round(report_dist, 2) if report_dist is not None else None,
                'bearing_error_deg': round(bearing_err_deg, 1),
                'room_label': room_label,
                'map_pose': map_pose,
                'reason': (
                    f"A cadeira não está voltada para o atuador '{dev_name}' "
                    f"({room_part}desvio angular de {bearing_err_deg:.0f}°). "
                    "Alinhe-se de frente para a porta antes de autorizar."
                ),
            }
        return {
            'enforced': True,
            'ok': True,
            'distance_m': round(report_dist, 2) if report_dist is not None else None,
            'bearing_error_deg': round(bearing_err_deg, 1) if bearing_err_deg is not None else None,
            'room_label': room_label,
            'map_pose': map_pose,
            'reason': '',
        }

    def check_open_proximity(self, device_id: str, observation_id: str) -> None:
        """Raise ValueError with an explicit PT-BR mismatch reason if observation/robot is far from device."""
        target_xy = None
        current_portal = self._current_portal(observation_id)
        if current_portal is not None:
            target_xy = (current_portal['x'], current_portal['y'])
        else:
            found = self.observation(observation_id)
            if found is not None:
                door, _ = found
                pos = door.get('position')
                if isinstance(pos, (list, tuple)) and len(pos) >= 2:
                    target_xy = (float(pos[0]), float(pos[1]))
        check = self._device_proximity_check(device_id, target_xy=target_xy)
        if not check['ok']:
            raise ValueError(check['reason'])

    def resolve(self,device_id,observation_id):
        with self.lock:bound=self.portal_bindings.get(observation_id)
        if bound is not None:
            if bound['device_id']!=device_id:return None
            with self.node.lock:epoch=self.node.motion_epoch
            current=self._current_portal(observation_id)
            if current is None or not self._matches_portal_binding(bound,current):return None
            if not self._device_proximity_check(device_id, target_xy=(current['x'], current['y']))['ok']:
                return None
            scene=self.continuity(device_id,observation_id)
            if (scene is None or scene['epoch']!=epoch or
                    (scene['map_id'],scene['generation'])!=(current['map_id'],current['generation'])):return None
            return scene
        found=self.observation(observation_id)
        if found is None:return None
        door,scene=found
        pos = door.get('position')
        target_xy = (float(pos[0]), float(pos[1])) if isinstance(pos, (list, tuple)) and len(pos) >= 2 else None
        if not self._device_proximity_check(device_id, target_xy=target_xy)['ok']:
            return None
        with self.lock:
            key=scene['map_id']+':'+observation_id
            binding=self.bindings.get(key)
        return scene if binding==device_id else None

    def continuity(self,device_id,observation_id):
        # The moving leaf may no longer look closed and its original image may
        # expire. Do not require another visual authorization mid-opening. Keep
        # the robot stopped, same session/epoch/binding and actuator feedback.
        node=self.node;mapping=node.mapping
        with mapping.lock:
            if mapping.suspended or mapping.persistence_status.get('localization')=='awaiting_slam_relocalization':return None
            scene={'map_id':mapping.store.manifest['map_id'],'generation':mapping.generation}
        with node.lock:
            if not node.stop_requested or node.navigation.active or not _base_stationary_for_door(node) or getattr(node,'reset_in_progress',False):return None
            scene['epoch']=node.motion_epoch
        with self.lock:
            portal=self.portal_bindings.get(observation_id)
            if portal is not None:
                return scene if (portal['device_id'],portal['map_id'],portal['generation'],portal['frame_id'])==(
                    device_id,scene['map_id'],scene['generation'],node.navigation.frame) else None
            binding=self.bindings.get(scene['map_id']+':'+observation_id)
        return scene if binding==device_id else None

    def bind(self,device_id,observation_id):
        with self.access.lock:
            if device_id not in self.access.devices:raise ValueError('Dispositivo não cadastrado')
        found=self.observation(observation_id)
        if found is None:raise ValueError('Pare a cadeira e reobserve a porta antes de vincular o dispositivo')
        door,scene=found
        pos = door.get('position')
        target_xy = (float(pos[0]), float(pos[1])) if isinstance(pos, (list, tuple)) and len(pos) >= 2 else None
        prox = self._device_proximity_check(device_id, target_xy=target_xy)
        if not prox['ok']:
            raise ValueError(prox['reason'])
        key=scene['map_id']+':'+observation_id
        with self.access._config_lock:
            with self.access.lock:
                if device_id not in self.access.devices:raise ValueError('Dispositivo não cadastrado')
                devices=list(self.access.devices.values())
            with self.lock:
                updated_bindings={**self.bindings,key:device_id}
            # Persist outside access.lock and self.lock so os.fsync never stalls feedback callbacks
            # and in-memory bindings only mutate after disk persistence succeeds.
            self.save_config(devices=devices,bindings=updated_bindings)
            with self.lock:
                self.bindings[key]=device_id

    def _find_matching_binding_key_and_entry(self, current):
        """Return (binding_key, entry) including symmetric jamb-* <-> portal-* carryover at the same doorway."""
        cid = str(current['id'])
        direct = self.portal_bindings.get(cid)
        if direct is not None and self._matches_portal_binding(direct, current, max_dist_m=.3):
            return cid, direct
        cross_prefix = 'jamb-' if cid.startswith('portal-') else ('portal-' if cid.startswith('jamb-') else None)
        if cross_prefix is not None:
            matches = [
                (math.hypot(bound['x'] - current['x'], bound['y'] - current['y']), bound_id, bound)
                for bound_id, bound in self.portal_bindings.items()
                if str(bound_id).startswith(cross_prefix)
                and self._matches_portal_binding(bound, current, max_dist_m=.65)
            ]
            if matches:
                matches.sort(key=lambda item: item[0])
                return matches[0][1], matches[0][2]
        return None, None

    def _find_matching_binding_for_current(self, current):
        _, entry = self._find_matching_binding_key_and_entry(current)
        return entry

    def _jamb_pose_from_camera(self, jamb_id, frame_id, *, expected_map_id=None, expected_generation=None):
        """Read live RGB-D jamb-* 3D pose from door_camera_view (call WITHOUT holding self.lock)."""
        mapping = getattr(self.node, 'mapping', None)
        if mapping is None:
            return None
        try:
            from nara_detection_preview import door_camera_view
            with mapping.lock:
                if mapping.suspended or mapping.persistence_status.get('localization') == 'awaiting_slam_relocalization':
                    return None
                if expected_generation is not None and mapping.generation != expected_generation:
                    return None
                if expected_map_id is not None and mapping.store.manifest.get('map_id') != expected_map_id:
                    return None
                cam_view = door_camera_view(mapping, time.monotonic()) if hasattr(mapping, 'closed_doors') else None
                mem = getattr(mapping, 'memory', None)
                pose = getattr(mem, 'last_visit_pose', None) if mem is not None else None
        except Exception:
            return None
        if not isinstance(cam_view, dict):
            return None
        if not (isinstance(pose, (list, tuple)) and len(pose) >= 3):
            pose = self._robot_map_pose()
        jamb_candidates = [
            *(cam_view.get('doors') or ()),
            *(d for d in (cam_view.get('door_candidates') or ())
              if isinstance(d, dict) and d.get('frame_geometry_status') == 'jamb_depth_measured'),
        ]
        for d in jamb_candidates:
            if not isinstance(d, dict) or str(d.get('id') or '').strip() != str(jamb_id):
                continue
            if frame_id and d.get('frame_id') != frame_id:
                continue
            if d.get('source') == 'rgbd_blocking_surface':
                continue
            if not all(isinstance(d.get(k), (int, float)) and not isinstance(d.get(k), bool) and math.isfinite(d[k])
                       for k in ('x', 'y')):
                continue
            jx, jy = float(d['x']), float(d['y'])
            raw_yaw = d.get('yaw')
            if isinstance(raw_yaw, (int, float)) and not isinstance(raw_yaw, bool) and math.isfinite(raw_yaw):
                jyaw = float(raw_yaw)
            elif isinstance(pose, (list, tuple)) and len(pose) >= 2:
                jyaw = math.atan2(float(pose[1]) - jy, float(pose[0]) - jx)
            else:
                continue
            return {'x': jx, 'y': jy, 'yaw': jyaw, 'frame_id': d.get('frame_id')}
        return None

    def _current_portal(self,portal_id,*,include_observations=True):
        """Resolve a currently observed portal in the active map session.

        A portal ID can be reused after a reset. Validate map, generation,
        frame and geometry every time; never infer device identity by distance.
        """
        portals = self._current_portals(include_observations=include_observations)
        direct = next((portal for portal in portals if portal['id']==portal_id),None)
        if direct is not None:
            return direct
        # Symmetric jamb-* <-> portal-* resolution at the same physical doorway:
        # 1) A bound jamb-* promoted to portal-*, OR
        # 2) A live jamb-* deduplicated against an existing portal-* in _current_portals().
        if str(portal_id).startswith('jamb-'):
            with self.lock:
                bound = self.portal_bindings.get(portal_id)
            if bound is not None:
                matched = next((p for p in portals if self._matches_portal_binding(bound, p, max_dist_m=.65)), None)
                if matched is not None:
                    return matched
            if portals:
                frame_id = portals[0].get('frame_id')
                jamb_pose = self._jamb_pose_from_camera(portal_id, frame_id)
                if jamb_pose is not None:
                    geo_matches = [
                        (math.hypot(p['x'] - jamb_pose['x'], p['y'] - jamb_pose['y']), p)
                        for p in portals
                        if str(p['id']).startswith('portal-')
                        and p.get('frame_id') == frame_id
                        and math.hypot(p['x'] - jamb_pose['x'], p['y'] - jamb_pose['y']) <= .65
                        and abs(math.cos(p['yaw'] - jamb_pose['yaw'])) >= .7
                    ]
                    if geo_matches:
                        geo_matches.sort(key=lambda item: item[0])
                        return geo_matches[0][1]
        return None

    def _current_portals(self,*,include_observations=True):
        from backend.agent.context import current_door_observations,visible_portals
        mapping=self.node.mapping
        with mapping.lock:
            if mapping.suspended or mapping.persistence_status.get('localization')=='awaiting_slam_relocalization':return []
            generation=mapping.generation
            map_id=mapping.store.manifest.get('map_id')
            # The conversational fallback can expose a historical portal when
            # an adapter has no preview. It must not bind device evidence.
            preview=getattr(mapping,'detection_preview',None)
            if preview is None:return []
        snapshot=mapping.snapshot(1)
        frame=snapshot.get('frame_id')
        if (not isinstance(map_id,str) or not map_id or not isinstance(frame,str) or not frame or
                frame!=self.node.navigation.frame or snapshot.get('persistence',{}).get('map_id')!=map_id or
                snapshot.get('persistence',{}).get('localization')=='awaiting_slam_relocalization'):return []
        tls = getattr(self, '_portal_resolve_tls', None)
        if tls is None:
            tls = threading.local()
            self._portal_resolve_tls = tls
        use_obs = bool(include_observations) and not getattr(tls, 'in_observations', False)
        verified = None
        if use_obs:
            tls.in_observations = True
            try:
                door_obs = current_door_observations(mapping,snapshot)
            finally:
                tls.in_observations = False
            verified={door.get('observed_portal_id', door['id']) for door in door_obs
                      if door.get('portal_geometry_verified')}
        fields=('id','x','y','yaw','distance_m','bearing_deg')
        current=[{**{key:portal[key] for key in fields},'map_id':map_id,'generation':generation,
                  'frame_id':frame,'_preview':preview} for portal in visible_portals(snapshot)
                 if (verified is None or portal['id'] in verified) and portal.get('frame_id')==frame
                 and all(isinstance(portal.get(k),(int,float)) and math.isfinite(portal[k]) for k in ('x','y','yaw'))]
        # Also include live RGB-D measured jamb-* doors with valid 3D map poses (e.g. closed motorized doors
        # detected on first approach before semantic_memory promotes them to portal-*).
        try:
            from nara_detection_preview import door_camera_view
            with mapping.lock:
                cam_view = door_camera_view(mapping, time.monotonic()) if hasattr(mapping, 'closed_doors') else None
        except Exception:
            cam_view = None
        if isinstance(cam_view, dict):
            pose = snapshot.get('semantic_memory', {}).get('last_visit_pose')
            if not (isinstance(pose, (list, tuple)) and len(pose) >= 3):
                pose = self._robot_map_pose()
            existing_ids = {p['id'] for p in current}
            jamb_candidates = [
                *(cam_view.get('doors') or ()),
                *(d for d in (cam_view.get('door_candidates') or ())
                  if isinstance(d, dict) and d.get('frame_geometry_status') == 'jamb_depth_measured'),
            ]
            for d in jamb_candidates:
                if not isinstance(d, dict):
                    continue
                did = str(d.get('id') or '').strip()
                if not did.startswith('jamb-') or did in existing_ids:
                    continue
                if d.get('frame_id') != frame or d.get('source') == 'rgbd_blocking_surface':
                    continue
                if not all(isinstance(d.get(k), (int, float)) and not isinstance(d.get(k), bool) and math.isfinite(d[k])
                           for k in ('x', 'y')):
                    continue
                jx, jy = float(d['x']), float(d['y'])
                if any(math.hypot(p['x'] - jx, p['y'] - jy) <= 0.45 for p in current):
                    continue
                raw_yaw = d.get('yaw')
                if isinstance(raw_yaw, (int, float)) and not isinstance(raw_yaw, bool) and math.isfinite(raw_yaw):
                    jyaw = float(raw_yaw)
                elif pose is not None:
                    jyaw = math.atan2(pose[1] - jy, pose[0] - jx)
                else:
                    continue
                if pose is not None:
                    dist_m = round(math.hypot(jx - pose[0], jy - pose[1]), 2)
                    bearing_deg = round(math.degrees(math.atan2(
                        math.sin(math.atan2(jy - pose[1], jx - pose[0]) - pose[2]),
                        math.cos(math.atan2(jy - pose[1], jx - pose[0]) - pose[2]),
                    )), 1)
                else:
                    dist_m = d.get('distance_m')
                    bearing_deg = d.get('bearing_deg')
                existing_ids.add(did)
                current.append({
                    'id': did,
                    'x': jx,
                    'y': jy,
                    'yaw': jyaw,
                    'distance_m': dist_m,
                    'bearing_deg': bearing_deg,
                    'map_id': map_id,
                    'generation': generation,
                    'frame_id': frame,
                    '_preview': preview,
                })
        with mapping.lock:
            return current if self._same_portal_session(map_id,generation,preview) else []

    @staticmethod
    def _matches_portal_binding(bound,current,max_dist_m=.3):
        return (all(bound[key]==current[key] for key in ('map_id','generation','frame_id')) and
                math.hypot(bound['x']-current['x'],bound['y']-current['y'])<=max_dist_m and
                abs(math.cos(bound['yaw']-current['yaw']))>=.7)

    def _same_portal_session(self,map_id,generation,preview):
        """Call with mapping.lock: do not reuse a replaced preview or map."""
        mapping=self.node.mapping
        return (not mapping.suspended and mapping.generation==generation and
                mapping.store.manifest.get('map_id')==map_id and
                mapping.persistence_status.get('localization')!='awaiting_slam_relocalization' and
                getattr(mapping,'detection_preview',None) is preview)

    def bind_portal(self,device_id,portal_id):
        """Admin-selected association, scoped to this runtime and map session."""
        if device_id not in self.access.devices:raise ValueError('Dispositivo não cadastrado')
        # Reject remote / wrong-room actuators BEFORE asking the user to stop-latch.
        pre_prox = self._device_proximity_check(device_id)
        if not pre_prox['ok']:
            raise ValueError(pre_prox['reason'])
        node=self.node
        with node.lock:
            if getattr(node,'reset_in_progress',False):
                raise ValueError('Reinício em andamento; aguarde antes de vincular o portal.')
            if node.navigation.active or not _base_stationary_for_door(node):
                raise ValueError('Pare a cadeira completamente (sem navegação ativa e velocidade zero) antes de vincular o portal.')
            if not node.stop_requested:
                raise ValueError('Ative a parada de segurança ("pare" ou botão Parar, stop_latched=True) antes de vincular o portal e abrir a porta.')
            epoch=node.motion_epoch
        # Snapshot and reprojection may take time; never block the stop lock.
        portal=self._current_portal(portal_id)
        if portal is None:raise ValueError('Portal não está visível e localizado no mapa atual')
        prox = self._device_proximity_check(device_id, target_xy=(portal['x'], portal['y']))
        if not prox['ok']:
            raise ValueError(prox['reason'])
        preview=portal.pop('_preview')
        with node.lock:
            # Never wait for map/config writers while holding the stop lock.
            if not node.mapping.lock.acquire(blocking=False):
                raise ValueError('Mapa ocupado; reobserve o portal e tente novamente')
            try:
                if not self.lock.acquire(blocking=False):
                    raise ValueError('Cadastro ocupado; tente novamente')
                try:
                    self._commit_portal_binding(node,portal_id,device_id,portal,preview,epoch)
                finally:self.lock.release()
            finally:node.mapping.lock.release()

    def _commit_portal_binding(self,node,portal_id,device_id,portal,preview,epoch):
        """Commit with node, map and binding locks held; never waits for I/O."""
        if (node.motion_epoch!=epoch or not node.stop_requested or node.navigation.active or
                not _base_stationary_for_door(node) or
                getattr(node,'reset_in_progress',False) or
                not self._same_portal_session(portal['map_id'],portal['generation'],preview)):
            raise ValueError('A posição ou observação mudou; reobserve o portal e tente novamente')
        # An actuator may not be attached to two different portals.
        if any(v['device_id']==device_id and key!=portal_id and
               (v['map_id'],v['generation'])==(portal['map_id'],portal['generation'])
               for key,v in self.portal_bindings.items()):
            raise ValueError('Dispositivo já vinculado a outro portal nesta sessão')
        existing=self.portal_bindings.get(portal_id)
        if existing and (existing['map_id'],existing['generation'])==(portal['map_id'],portal['generation']) and existing['device_id']!=device_id:
            raise ValueError('Portal já vinculado a outro dispositivo nesta sessão')
        self.portal_bindings[portal_id]={**portal,'device_id':device_id}

    def portal_has_binding(self, portal_id, map_id, generation, frame_id):
        pid_str = str(portal_id or '')
        with self.lock:
            bound = self.portal_bindings.get(portal_id)
            if (bound is not None and
                    (bound['map_id'], bound['generation'], bound['frame_id']) == (map_id, generation, frame_id)):
                return True
            if pid_str.startswith('portal-'):
                cross_bindings = [
                    dict(b) for k, b in self.portal_bindings.items()
                    if str(k).startswith('jamb-')
                    and (b['map_id'], b['generation'], b['frame_id']) == (map_id, generation, frame_id)
                ]
            elif pid_str.startswith('jamb-'):
                cross_bindings = [
                    dict(b) for k, b in self.portal_bindings.items()
                    if str(k).startswith('portal-')
                    and (b['map_id'], b['generation'], b['frame_id']) == (map_id, generation, frame_id)
                ]
            else:
                return False
        if not cross_bindings:
            return False
        # Acquire mapping state strictly AFTER releasing self.lock (never invert mapping.lock -> self.lock).
        if pid_str.startswith('jamb-'):
            jamb_pose = self._jamb_pose_from_camera(
                pid_str, frame_id, expected_map_id=map_id, expected_generation=generation,
            )
            if jamb_pose is None:
                return False
            cand = {
                'map_id': map_id, 'generation': generation, 'frame_id': frame_id,
                'x': jamb_pose['x'], 'y': jamb_pose['y'], 'yaw': jamb_pose['yaw'],
            }
            return any(self._matches_portal_binding(b, cand, max_dist_m=.65) for b in cross_bindings)
        mapping = getattr(self.node, 'mapping', None)
        if mapping is None:
            return False
        portals = None
        mem = getattr(mapping, 'memory', None)
        if mem is not None and hasattr(mem, 'portals'):
            with mapping.lock:
                if mapping.generation != generation or mapping.store.manifest.get('map_id') != map_id:
                    return False
                raw_portals = getattr(mem, 'portals', None)
                if isinstance(raw_portals, list):
                    portals = [dict(p) for p in raw_portals if isinstance(p, dict)]
        if portals is None and callable(getattr(mapping, 'snapshot', None)):
            try:
                snap = mapping.snapshot(0)
                if (isinstance(snap, dict)
                        and snap.get('persistence', {}).get('map_id') == map_id):
                    raw_p = (snap.get('semantic_memory') or {}).get('portals')
                    if isinstance(raw_p, list):
                        portals = [p for p in raw_p if isinstance(p, dict)]
            except Exception:
                return False
        if not portals:
            return False
        target = next((p for p in portals if p.get('id') == portal_id), None)
        if not isinstance(target, dict) or target.get('frame_id') != frame_id:
            return False
        if not all(isinstance(target.get(k), (int, float)) and not isinstance(target.get(k), bool) and math.isfinite(target[k])
                   for k in ('x', 'y', 'yaw')):
            return False
        cand = {
            'map_id': map_id, 'generation': generation, 'frame_id': frame_id,
            'x': float(target['x']), 'y': float(target['y']), 'yaw': float(target['yaw']),
        }
        return any(self._matches_portal_binding(b, cand, max_dist_m=.65) for b in cross_bindings)

    def mechanism_is_open(self, device_id):
        """Require fresh JointState where EVERY declared joint satisfies open tolerance."""
        with self.access.lock:
            device = self.access.devices.get(device_id)
            feedback = self.access.feedback.get(device_id)
            return (device is not None
                    and self.access._fresh(device_id, feedback, self.access.clock())
                    and device.positions_open(feedback.get('positions')))

    def mechanism_is_closed(self, device_id):
        """Require fresh JointState where EVERY declared joint satisfies closed tolerance."""
        with self.access.lock:
            device = self.access.devices.get(device_id)
            feedback = self.access.feedback.get(device_id)
            return (device is not None
                    and self.access._fresh(device_id, feedback, self.access.clock())
                    and device.positions_closed(feedback.get('positions')))

    def portal_mechanism_evidence(self,portal_id):
        """Current mechanism position only; never a clearance/traversal verdict."""
        # Never re-enter current_door_observations() while confirm_real_sensor_opening()
        # is already evaluating live observations on this thread (prevents RecursionError).
        current=self._current_portal(portal_id,include_observations=False)
        if current is None:return None
        preview=current.pop('_preview')
        with self.lock:
            binding_id, bound = self._find_matching_binding_key_and_entry(current)
        if not bound:return None
        device_id=bound['device_id']
        with self.access.lock:
            device=self.access.devices.get(device_id);feedback=self.access.feedback.get(device_id)
            if device is None or not self.access._fresh(device_id,feedback,self.access.clock()):return None
            positions=dict(feedback.get('positions') or {})
            is_open=device.positions_open(positions)
            is_closed=device.positions_closed(positions)
            evidence={'portal_id':portal_id,'binding_id':binding_id,'device_id':device_id,'map_id':current['map_id'],
                    'generation':current['generation'],'frame_id':current['frame_id'],
                    'state':'mechanism_open' if is_open else 'mechanism_not_open',
                    'closed':is_closed,
                    'position':feedback['position'],'positions':positions,
                    'joint_names':list(device.joint_names),
                    'source_stamp_ns':feedback.get('source_stamp_ns')}
        with self.node.mapping.lock:
            if not self._same_portal_session(current['map_id'],current['generation'],preview):return None
        return evidence

    def mechanism_remains_open(self, evidence):
        """Check a measured portal's bound device during movement.

        The camera may lose the jambs as the robot enters the opening. The
        device must keep reporting fresh open position in the same session.
        """
        mapping = self.node.mapping
        with mapping.lock:
            if (mapping.suspended or mapping.generation != evidence['generation']
                    or mapping.store.manifest.get('map_id') != evidence['map_id']
                    or mapping.persistence_status.get('localization') == 'awaiting_slam_relocalization'
                    or self.node.navigation.frame != evidence['frame_id']):
                return False
        with self.lock:
            lookup_id = evidence.get('binding_id') or evidence['portal_id']
            bound = self.portal_bindings.get(lookup_id) or self.portal_bindings.get(evidence['portal_id'])
            if not bound or any(bound[key] != evidence[key]
                                for key in ('map_id', 'generation', 'frame_id', 'device_id')):
                return False
        with self.access.lock:
            device = self.access.devices.get(evidence['device_id'])
            feedback = self.access.feedback.get(evidence['device_id'])
            return (device is not None and self.access._fresh(evidence['device_id'], feedback, self.access.clock())
                    and device.positions_open(feedback.get('positions')))

    def save_config(self,*,devices=None,bindings=None):
        if self.path is None:raise ValueError('Cadastro de dispositivos não configurado')
        if devices is None:
            with self.access.lock:
                devices=list(self.access.devices.values())
        if bindings is None:
            with self.lock:
                bindings=dict(self.bindings)
        serialized_devices = []
        for d in devices:
            entry = d.model_dump()
            meta = self.device_metadata.get(d.id)
            if isinstance(meta, dict):
                for key in _DEVICE_META_KEYS:
                    if key in meta:
                        entry[key] = meta[key]
            serialized_devices.append(entry)
        private_json(self.path,{'devices':serialized_devices,'bindings':dict(bindings)})

    def password(self,device_id,password):
        def _persist(devices):
            with self.lock:
                bindings=dict(self.bindings)
            self.save_config(devices=devices,bindings=bindings)
        self.access.set_password(device_id,password,persist=_persist)

    def snapshot(self,owner):
        result=self.access.snapshot(owner);result['doors']=[]
        with getattr(self.node, 'lock', threading.RLock()):
            result['stop_latched'] = bool(getattr(self.node, 'stop_requested', True))
            result['stationary'] = bool(
                _base_stationary_for_door(self.node)
                and not getattr(getattr(self.node, 'navigation', None), 'active', False)
            )
        mqtt_doors=getattr(self,'mqtt_doors',None)
        if mqtt_doors is not None:
            try:result['mqtt_doors']=mqtt_doors.snapshot()
            except Exception:result['mqtt_doors']={'configured':True,'available':False,'error':'snapshot_failed','doors':[]}
        if not self.access.devices:return result
        mapping=self.node.mapping
        with mapping.lock:
            poses=dict(mapping.slam_poses);map_id=mapping.store.manifest['map_id']
        for door in mapping.closed_doors.snapshot(poses):
            if door.get('source')=='rgbd_blocking_surface':continue
            if door.get('age_s') is None or door['age_s']>20:continue
            with self.lock:device=self.bindings.get(map_id+':'+door['id'])
            result['doors'].append({'id':door['id'],'device_id':device,'kind':door['kind'],
                'age_s':door['age_s'],'keyframe_id':door['keyframe_id'],'bbox':door.get('bbox')})
        for portal in self._current_portals():
            with self.lock:bound=self._find_matching_binding_for_current(portal)
            device_id=bound['device_id'] if bound else None
            result['doors'].append({'id':portal['id'],'device_id':device_id,'source':'portal',
                                    'distance_m':portal['distance_m'],'bearing_deg':portal['bearing_deg']})
        with self.access.lock:
            for d in result['devices']:
                dev = self.access.devices.get(d['id'])
                d['password_configured'] = bool(
                    dev and isinstance(dev.password_hash, str) and dev.password_hash.startswith('scrypt$')
                )
        for d in result['devices']:
            prox = self._device_proximity_check(d['id'])
            if prox.get('room_label'):
                d['room_label'] = prox['room_label']
            if prox.get('map_pose'):
                d['map_pose'] = prox['map_pose']
            if prox.get('enforced'):
                d['distance_m'] = prox['distance_m']
                d['bearing_error_deg'] = prox['bearing_error_deg']
                d['in_range'] = bool(prox['ok'])
                if not prox['ok']:
                    d['proximity_warning'] = prox['reason']
        return result


@router.get('/api/door-access')
def state(user=Depends(session)):
    result=runtime().snapshot(user['username']);result['can_configure']=user['role']=='admin';return result


@router.post('/api/door-access/open',status_code=202)
async def open_door(request:Request,user=Depends(session)):
    rt=runtime()
    if _node_shadow_mode(rt.node):
        raise HTTPException(409,'[MODO SOMBRA] Abertura de portas está desativada em modo somente leitura')
    req=await payload(request,AccessRequest)
    pin=req.password.get_secret_value() if req.password is not None else None
    try:
        await asyncio.to_thread(rt.check_open_proximity,req.device_id,req.observation_id)
        return await asyncio.to_thread(rt.access.start,req.device_id,user['username'],pin,req.observation_id)
    except ValueError as exc:raise HTTPException(409,str(exc))


@router.post('/api/door-access/password')
async def set_password(request:Request,user=Depends(admin)):
    req=await payload(request,PasswordRequest)
    try:await asyncio.to_thread(runtime().password,req.device_id,req.password.get_secret_value())
    except ValueError as exc:raise HTTPException(409,str(exc))
    return {'status':'configured'}


@router.post('/api/door-access/bind')
def bind(req:BindingRequest,user=Depends(admin)):
    try:runtime().bind(req.device_id,req.observation_id)
    except ValueError as exc:raise HTTPException(409,str(exc))
    return {'status':'bound'}


@router.post('/api/door-access/bind-portal')
def bind_portal(req:PortalBindingRequest,user=Depends(admin)):
    try:runtime().bind_portal(req.device_id,req.portal_id)
    except ValueError as exc:raise HTTPException(409,str(exc))
    return {'status':'bound','scope':'current_map_session'}


@router.post('/api/door-access/{operation_id}/cancel')
def cancel(operation_id:str,user=Depends(session)):
    try:return runtime().access.cancel(operation_id,user['username'])
    except ValueError as exc:raise HTTPException(404,str(exc))
