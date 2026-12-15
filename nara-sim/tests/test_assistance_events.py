"""Exact Nav2 mission -> factual private notice -> existing conversation history."""
import sys,time
import os
from pathlib import Path
from unittest.mock import AsyncMock,Mock,patch
from fastapi.testclient import TestClient
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_manual_door_assistance import fixture
from backend.agent.context import scene_identity
from backend.agent.conversation import ConversationMemory
from nara_web_server import app,SHARED_STATE


def test_local_operator_can_acknowledge_a_requested_closed_door_without_motion():
    from fastapi import Response
    from backend.auth import COOKIE, issue_session
    from backend.agent.state import RobotAction

    agent, state, snapshot, nav = fixture()
    agent.ros_node.robot_codename = 'alfa'
    agent.node_cross_door(state)
    state['action_plan'] = RobotAction(action_type='assist_door', target_id='glass-observed',
                                       door_assistance='request_help', explanation='Pedir ajuda.')
    conversation_id = 'alice-assistance-001'
    agent.command_lock = agent.ros_node.lock
    agent.conversations = ConversationMemory()
    turn, _ = agent.conversations.begin(conversation_id, 'Chame alguém para abrir.')
    agent.conversations.finish(conversation_id, turn, 'Registrei o pedido de ajuda.')

    def run_command(_message, **scope):
        state['conversation_id'] = scope['conversation_id']
        state['can_request_operator_help'] = scope.get('can_request_operator_help', False)
        return agent.node_assist_door(state)['execution_result']

    def login(client, role):
        response = Response()
        issue_session(response, 'tester', role)
        cookie = response.headers['set-cookie'].split(';', 1)[0].split('=', 1)[1]
        client.cookies.set(COOKIE, cookie)

    with patch.dict(SHARED_STATE, {'agent_system':agent, 'last_chat_messages':[]}), \
         patch.dict(os.environ, {'NARA_AI_ENABLED':'1'}), \
         patch('nara_web_server.broadcast_event', new=AsyncMock()), \
         patch('backend.auth.signing_key', return_value=b'unit-test-key'), \
         patch.object(agent, 'process_command', side_effect=run_command), TestClient(app) as client:
        path = '/api/assistance/door-help'
        chat = {'message':'Chame alguém para abrir.', 'conversation_id':conversation_id}
        agent.manual_door_dialogues.offer(conversation_id, 'glass-observed', 'glass_sliding',
            scene_identity(agent.ros_node, snapshot), nav.snapshot())
        unauthenticated = client.post('/api/chat', json=chat)
        assert 'Não há um canal de chamada configurado' in unauthenticated.json()['reply']
        assert client.get(path).status_code == 401

        agent.manual_door_dialogues.offer(conversation_id, 'glass-observed', 'glass_sliding',
            scene_identity(agent.ros_node, snapshot), nav.snapshot())
        login(client, 'usuario')
        reply = client.post('/api/chat', json=chat)
        assert 'painel do operador' in reply.json()['reply']
        assert client.get(path).status_code == 403
        assert client.post(path, json={'id':'0'*32}).status_code == 403

        login(client, 'admin')
        request = client.get(path).json()['request']
        assert set(request) == {'id','robot','door_kind'}
        assert request['robot'] == 'alfa'
        assert client.post(path, json={'id':'0'*32}).status_code == 409
        events = '/api/chat/events'
        assert client.post(events, json={'conversation_id':conversation_id}).json()['events'] == []
        assert client.post(path, json={'id':request['id']}).status_code == 200
        assert client.get(path).json()['request'] is None
        assert client.post(path, json={'id':request['id']}).status_code == 409
        login(client, 'usuario')
        receipt, = client.post(events, json={'conversation_id':conversation_id}).json()['events']
        assert receipt['stage'] == 'door_help_received'
        assert receipt['text'] == 'O operador confirmou o recebimento do seu pedido de ajuda para abrir a porta.'
        assert client.post(events, json={'conversation_id':'alice-assistance-002'}).json()['events'] == []
        assert client.post(events, json={'conversation_id':conversation_id}).json()['events'] == [receipt]
        _, history = agent.conversations.begin(conversation_id, 'O operador recebeu?')
        assert [item['content'] for item in history].count(receipt['text']) == 1

        agent.manual_door_dialogues.offer(conversation_id, 'glass-observed', 'glass_sliding',
            scene_identity(agent.ros_node, snapshot), nav.snapshot())
        assert 'painel do operador' in client.post('/api/chat', json=chat).json()['reply']
        login(client, 'admin')
        new_request = client.get(path).json()['request']
        nav.snapshot.return_value = {'status':'navigating','active':True,'token':6}
        assert client.post(path, json={'id':new_request['id']}).status_code == 409
        nav.snapshot.return_value = {'status':'idle','active':False,'token':6}
        assert client.get(path).json()['request'] is None
    nav.send_nav2_goal.assert_not_called()


def setup():
    agent,state,snapshot,nav=fixture()
    agent.ros_node.current_linear_speed=0.;agent.ros_node.current_angular_speed=0.
    agent.ros_node.odom_received=time.monotonic()
    agent.conversations=ConversationMemory()
    ticket,_=agent.conversations.begin('alice','Aproxime do puxador.')
    agent.conversations.finish('alice',ticket,'Enviei a aproximação, aguarde a chegada.')
    agent.node_cross_door(state)
    scene=scene_identity(agent.ros_node,snapshot)
    goal={'x':2.,'y':1.,'yaw':.4}
    agent.manual_door_dialogues.approach('alice',scene,goal,17)
    nav.snapshot.return_value={'token':17,'active':True,'status':'navigating'}
    return agent,snapshot,nav


def arrive(snapshot,nav):
    snapshot['semantic_memory']['last_visit_pose']=[2.,1.,.4]
    nav.snapshot.return_value={'token':17,'active':False,'status':'succeeded'}


def test_grip_preflight_requires_remaining_inside_the_measured_goal_envelope():
    from backend.agent.state import RobotAction

    agent, snapshot, nav = setup()
    node = agent.ros_node
    start = scene_identity(node, snapshot)
    goal = {'x':2., 'y':1., 'yaw':.4, 'position_margin_m':.02, 'yaw_margin_rad':.02}
    agent.manual_door_dialogues.approach('alice', start, goal, 17)
    arrive(snapshot, nav)
    assert agent.assistance_events('alice')[0]['stage'] == 'at_handle'
    node.handle_preflight = Mock()
    snapshot['semantic_memory']['last_visit_pose'] = [2.03, 1., .4]
    action = RobotAction(action_type='assist_door', door_assistance='status',
                         explanation='Verificar a pegada.', target_id='glass-observed')
    reply = agent.node_assist_door(dict(conversation_id='alice', action_plan=action))
    assert 'mudou' in reply['execution_result']
    node.handle_preflight.assert_not_called()


def test_only_measured_arrival_emits_once_and_enters_the_same_history_without_fake_user():
    agent,snapshot,nav=setup()
    assert agent.assistance_events('alice')==[]
    arrive(snapshot,nav)
    events=agent.assistance_events('alice');assert len(events)==1
    assert events[0]['stage']=='at_handle' and 'Ainda falta confirmar' in events[0]['text']
    assert 'não autorizei' in events[0]['text']
    assert agent.assistance_events('alice')==events
    assert agent.assistance_events('bob')==[]
    _,history=agent.conversations.begin('alice','Posso segurar?')
    assert [m['content'] for m in history].count(events[0]['text'])==1
    assert history[-1]=={'role':'assistant','content':events[0]['text']}
    assert sum(m['role']=='user' for m in history)==1
    nav.send_nav2_goal.assert_not_called()
    assert not hasattr(agent.ros_node,'manual_pull_session')


def test_success_code_alone_or_stop_or_another_mission_cannot_emit_ready_for_grip():
    for fault in ('pose','stop','epoch','nav_token','result'):
        agent,snapshot,nav=setup();arrive(snapshot,nav)
        if fault=='pose':snapshot['semantic_memory']['last_visit_pose']=[3.,1.,.4]
        elif fault=='stop':agent.ros_node.stop_requested=True
        elif fault=='epoch':agent.ros_node.motion_epoch+=1
        elif fault=='nav_token':nav.snapshot.return_value['token']=18
        elif fault=='result':nav.snapshot.return_value['status']='failed'
        events=agent.assistance_events('alice')
        assert len(events)==1 and events[0]['stage']=='approach_interrupted'
        # A later success-shaped snapshot must not resurrect failed arrival.
        agent.ros_node.stop_requested=False;arrive(snapshot,nav)
        assert agent.assistance_events('alice')==events


def test_old_arrival_notice_is_replaced_by_invalidation_instead_of_claiming_current_stopped_pose():
    agent,snapshot,nav=setup();arrive(snapshot,nav)
    arrived=agent.assistance_events('alice')[0]
    snapshot['semantic_memory']['last_visit_pose']=[4.,1.,.4]
    interrupted=agent.assistance_events('alice')[0]
    assert interrupted['id']!=arrived['id'] and interrupted['stage']=='approach_interrupted'


def test_chat_can_retry_grip_preflight_after_transient_odometry_loss_at_handle():
    from backend.agent.state import RobotAction

    agent, snapshot, nav = setup()
    arrive(snapshot, nav)
    assert agent.assistance_events('alice')[0]['stage'] == 'at_handle'
    node = agent.ros_node
    node.handle_preflight = Mock(return_value='Verificação da pegada concluída.')
    action = RobotAction(action_type='assist_door', door_assistance='status',
                         explanation='Verificar a pegada.', target_id='glass-observed')
    state = dict(conversation_id='alice', action_plan=action)

    node.odom_received = time.monotonic() - 1.
    reply = agent.node_assist_door(state)['execution_result']
    assert 'Aguardo' in reply
    node.handle_preflight.assert_not_called()
    assert agent.assistance_events('alice') == []

    node.odom_received = time.monotonic()
    assert agent.node_assist_door(state)['execution_result'] == 'Verificação da pegada concluída.'
    node.handle_preflight.assert_called_once()

    node.current_angular_speed = .05
    assert 'mudou' in agent.node_assist_door(state)['execution_result']
    node.handle_preflight.assert_called_once()


def test_only_current_approach_reports_nav2_control_veto_to_its_conversation():
    for token in (16, 17):
        agent,snapshot,nav=setup()
        nav.snapshot.return_value={'token':17,'active':False,'status':'failed',
            'events':[{'token':token,'status':'failed','event':'EVENT_NAVIGATION_RESULT',
                       'failure_reason':'no_valid_control'}]}
        event,=agent.assistance_events('alice')
        assert event['stage']=='approach_interrupted'
        assert ('comando de movimento válido' in event['text']) is (token==17)
        assert agent.assistance_events('bob')==[]
        nav.send_nav2_goal.assert_not_called()


def test_arrival_notice_waits_for_actual_stop_and_recent_encoder_feedback():
    agent,snapshot,nav=setup();arrive(snapshot,nav)
    for field,value in [('current_linear_speed',.03),('current_angular_speed',.05),('odom_received',0.)]:
        original=getattr(agent.ros_node,field);setattr(agent.ros_node,field,value)
        assert agent.assistance_events('alice')==[]
        setattr(agent.ros_node,field,original)
    assert agent.assistance_events('alice')[0]['stage']=='at_handle'

def test_chat_cannot_mark_handle_arrival_while_base_is_still_moving():
    agent, snapshot, nav = setup()
    arrive(snapshot, nav)
    node = agent.ros_node
    node.current_linear_speed = .04
    dialogue = agent.manual_door_dialogues
    pending = dialogue.context('alice', scene_identity(node,snapshot), nav.snapshot())
    assert pending['stage']=='approaching' and not pending['invalidated']
    node.current_linear_speed = 0.
    assert agent.assistance_events('alice')[0]['stage']=='at_handle'


def test_arrival_waits_for_the_localization_sample_after_nav2_result():
    agent, snapshot, nav = setup()
    arrived_at = time.monotonic()
    nav.snapshot.return_value = {'token':17,'active':False,'status':'succeeded',
        'events':[{'event':'EVENT_NAVIGATION_RESULT','token':17,'status':'succeeded',
                   'received_monotonic_s':arrived_at}]}
    snapshot['last_visit_pose_received_monotonic_s'] = arrived_at - .1
    assert agent.assistance_events('alice') == []
    snapshot['semantic_memory']['last_visit_pose'] = [2.,1.,.4]
    snapshot['last_visit_pose_received_monotonic_s'] = time.monotonic()
    assert agent.assistance_events('alice')[0]['stage']=='at_handle'


def test_missing_localization_after_result_expires_without_unlocking_arrival():
    agent, snapshot, nav = setup()
    arrive(snapshot, nav)
    arrived_at = time.monotonic() - 2.1
    nav.snapshot.return_value['events'] = [{'event':'EVENT_NAVIGATION_RESULT','token':17,
        'status':'succeeded','received_monotonic_s':arrived_at}]
    snapshot['last_visit_pose_received_monotonic_s'] = arrived_at - .1
    failed = agent.assistance_events('alice')
    assert failed[0]['stage']=='approach_interrupted'
    snapshot['last_visit_pose_received_monotonic_s'] = time.monotonic()
    assert agent.assistance_events('alice') == failed


def test_http_delivers_only_requested_conversation_without_model_inference_or_global_broadcast():
    agent,snapshot,nav=setup();arrive(snapshot,nav)
    # Same ID format enforced by chat. Test fixture uses a short owner key;
    # rename to represent a browser-generated opaque conversation identifier.
    key='a'*32
    agent.manual_door_dialogues.entries[key]=agent.manual_door_dialogues.entries.pop('alice')
    agent.conversations.entries[key]=agent.conversations.entries.pop('alice')
    with patch.dict(SHARED_STATE,{'agent_system':agent}),patch.dict('os.environ',{'NARA_AI_ENABLED':'1'}),\
         patch('backend.agent.intent.requests.post',side_effect=AssertionError('No model for notifications')),\
         patch('nara_web_server.broadcast_event',side_effect=AssertionError('Do not broadcast private notices')):
        client=TestClient(app)
        response=client.post('/api/chat/events',json={'conversation_id':key})
        assert response.status_code==200 and response.json()['events'][0]['stage']=='at_handle'
        assert client.post('/api/chat/events',json={'conversation_id':'b'*32}).json()=={'events':[]}
        assert client.post('/api/chat/events',json={'conversation_id':'bad'}).status_code==422
    with patch.dict(SHARED_STATE,{'agent_system':agent}),patch.dict('os.environ',{'NARA_AI_ENABLED':'0'}):
        assert TestClient(app).post('/api/chat/events',json={'conversation_id':key}).json()=={'events':[]}


def test_http_reports_measured_grip_and_sensor_interruption_to_the_same_conversation():
    from backend.agent.manual_pull_session import ManualPullSession
    from core.manual_pull import PullLimits

    agent, snapshot, nav = setup()
    arrive(snapshot, nav)
    node = agent.ros_node
    node.odom_received = time.monotonic()
    owner = 'a' * 32
    agent.manual_door_dialogues.entries[owner] = agent.manual_door_dialogues.entries.pop('alice')
    agent.conversations.entries[owner] = agent.conversations.entries.pop('alice')
    scene = {**scene_identity(node, snapshot), 'navigation_token': 17, 'navigation_active': False}
    clock = [10.]
    limits = PullLimits(force_n=8., torque_nm=2., hand_error_m=.08, speed_mps=.04, distance_m=.25, slip_m=.08)
    session = ManualPullSession(limits, clock=lambda: clock[0])
    node.manual_pull_session = session
    session.begin(owner, scene, 'glass-observed', .25)
    motion = dict(travel_m=0., opening_m=0., clearance_ok=True, direction_ok=True)

    with patch.dict(SHARED_STATE, {'agent_system': agent}), patch.dict('os.environ', {'NARA_AI_ENABLED': '1'}):
        client = TestClient(app)
        def poll(key=owner):
            response = client.post('/api/chat/events', json={'conversation_id': key})
            assert response.status_code == 200
            return response.json()['events']

        assert poll() == []
        for _ in range(5):
            session.observe(grip=True, force_n=1.8, torque_nm=.1, hand_error_m=.01)
            clock[0] += .08
        [notice] = poll()
        assert notice['stage'] == 'grip_ready'
        assert notice['navigation_token'] == 17
        assert poll() == [notice]
        assert poll('b' * 32) == []
        assert session.tick(scene, **motion) == 0.
        step = session.context(owner, scene)
        consent = session.apply(owner, scene, step['operation_id'], step['revision'], 'confirm_grip')
        assert consent['stage'] == 'awaiting_consent' and session.tick(scene, **motion) == 0.
        assert poll() == []
        session.observe(grip=False, force_n=1., torque_nm=.1, hand_error_m=.01)
        [interruption] = poll()
        assert interruption['stage'] == 'pull_interrupted'
        assert interruption['id'] != notice['id']
        assert poll('b' * 32) == []
        assert session.tick(scene, **motion) == 0.
        _, history = agent.conversations.begin(owner, 'O que aconteceu?')
        assert sum(m['content'] == notice['text'] for m in history) == 1
        assert history[-1]['content'] == interruption['text']


def test_fastapi_lifespan_starts_and_cancels_telemetry_task_cleanly_with_zero_warnings():
    import warnings
    import nara_web_server as web

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always', DeprecationWarning)
        with TestClient(web.app) as client:
            assert web.SERVER_LOOP is not None
            assert web.TELEMETRY_TASK is not None and not web.TELEMETRY_TASK.done()
            task_ref = web.TELEMETRY_TASK
            resp = client.get('/api/state')
            assert resp.status_code == 200
        assert web.SERVER_LOOP is None
        assert web.TELEMETRY_TASK is None
        assert task_ref.done()
    dep_warnings = [w for w in caught if issubclass(w.category, DeprecationWarning)]
    assert dep_warnings == [], f'Unexpected DeprecationWarnings: {dep_warnings}'


def test_concurrent_motion_and_nav_endpoints_return_409_during_active_manual_pull():
    from types import SimpleNamespace
    from backend.agent.manual_pull_session import ManualPullSession
    from core.manual_pull import PullLimits

    agent, snapshot, nav = setup()
    arrive(snapshot, nav)
    node = agent.ros_node
    node.odom_received = time.monotonic()
    node.stop_requested = False
    node.motion_epoch = 7
    node.publish_twist = Mock(return_value=True)
    nav.send = Mock(return_value=(True, 'ok'))
    agent.command_lock = node.lock
    agent.exploration = SimpleNamespace(active=False, start=Mock(return_value=(True, 'ok')))

    owner = 'c' * 32
    scene = {**scene_identity(node, snapshot), 'navigation_token': 17, 'navigation_active': False}
    clock = [20.0]
    limits = PullLimits(force_n=8., torque_nm=2., hand_error_m=.08, speed_mps=.04, distance_m=.25, slip_m=.08)
    session = ManualPullSession(limits, clock=lambda: clock[0])
    session.begin(owner, scene, 'glass-observed', .25)
    node.manual_pull_session = session

    with patch.dict(SHARED_STATE, {'ros_node': node, 'agent_system': agent}), \
         patch.dict(os.environ, {'NARA_AI_ENABLED': '1'}):
        with TestClient(app) as client:
            assert client.post('/api/motion', json={'motion_epoch': 7, 'linear': 0.1, 'angular': 0.0}).status_code == 409
            assert client.post('/api/navigation/goal', json={'x': 1.0, 'y': 0.0, 'yaw': 0.0}).status_code == 409
            assert client.post('/api/explore/start').status_code == 409
    node.publish_twist.assert_not_called()
    nav.send.assert_not_called()
    agent.exploration.start.assert_not_called()


def test_pull_segment_complete_and_pull_released_events_are_owner_scoped():
    from backend.agent.manual_pull_session import ManualPullSession
    from core.manual_pull import PullLimits

    agent, snapshot, nav = setup()
    arrive(snapshot, nav)
    node = agent.ros_node
    node.odom_received = time.monotonic()
    owner = 'd' * 32
    agent.manual_door_dialogues.entries[owner] = agent.manual_door_dialogues.entries.pop('alice')
    agent.conversations.entries[owner] = agent.conversations.entries.pop('alice')
    scene = {**scene_identity(node, snapshot), 'navigation_token': 17, 'navigation_active': False}
    clock = [30.0]
    limits = PullLimits(force_n=8., torque_nm=2., hand_error_m=.08, speed_mps=.04, distance_m=.25, slip_m=.08)
    session = ManualPullSession(limits, clock=lambda: clock[0])
    node.manual_pull_session = session
    session.begin(owner, scene, 'glass-observed', .25)

    for _ in range(5):
        session.observe(grip=True, force_n=1.5, torque_nm=.1, hand_error_m=.01)
        clock[0] += .08
    for choice in ('confirm_grip', 'authorize_pull'):
        ctx = session.context(owner, scene)
        session.apply(owner, scene, ctx['operation_id'], ctx['revision'], choice)
    assert session.tick(scene, travel_m=0.0, opening_m=0.0, clearance_ok=True, direction_ok=True) == 0.04
    assert session.tick(scene, travel_m=0.25, opening_m=0.25, clearance_ok=True, direction_ok=True) == 0.0

    with patch.dict(SHARED_STATE, {'agent_system': agent}), patch.dict(os.environ, {'NARA_AI_ENABLED': '1'}):
        with TestClient(app) as client:
            ev_complete = client.post('/api/chat/events', json={'conversation_id': owner}).json()['events']
            assert len(ev_complete) == 1 and ev_complete[0]['stage'] == 'pull_segment_complete'
            assert client.post('/api/chat/events', json={'conversation_id': 'e' * 32}).json()['events'] == []

            ctx_done = session.context(owner, scene)
            session.confirm_release(owner, scene, ctx_done['operation_id'], separated=True, retracted=True, base_stopped=True)
            ev_released = client.post('/api/chat/events', json={'conversation_id': owner}).json()['events']
            assert len(ev_released) == 1 and ev_released[0]['stage'] == 'pull_released'
            assert client.post('/api/chat/events', json={'conversation_id': 'e' * 32}).json()['events'] == []
