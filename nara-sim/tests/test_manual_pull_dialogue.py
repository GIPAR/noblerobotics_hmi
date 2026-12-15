"""Graph -> typed turn -> real consent supervisor, without actuator publishing."""
import sys,json
from pathlib import Path
from unittest.mock import patch
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_manual_door_assistance import fixture
from tools.test_intent_parser import response
from core.manual_pull import PullLimits
from backend.agent.manual_pull_session import ManualPullSession
from backend.agent.context import scene_identity


def setup():
    agent,state,snapshot,nav=fixture();agent.text_model_name='test';agent.ollama_base_url='http://unused'
    clock=[10.];scene={**scene_identity(agent.ros_node,snapshot),'navigation_token':5,'navigation_active':False,'stop_latched':False}
    session=ManualPullSession(PullLimits(force_n=8.,torque_nm=2.,hand_error_m=.08,speed_mps=.04,distance_m=.25,slip_m=.08),clock=lambda:clock[0])
    session.begin('alice',scene,'glass-observed',.25);agent.ros_node.manual_pull_session=session
    state['user_input']='Estou segurando com firmeza.'
    return agent,state,scene,session,clock


def parsed(agent,state,choice):
    with patch('backend.agent.intent.requests.post',return_value=response(content=json.dumps({'choice':choice}))):
        return {**state,**agent.node_parse_intent(state)}


def measure(session,clock):
    for _ in range(5):session.observe(grip=True,force_n=1.8,torque_nm=.1,hand_error_m=.01);clock[0]+=.08


def test_graph_keeps_separate_sensor_confirmation_and_authorization_question():
    agent,state,scene,session,clock=setup()
    assert session.context('bob',scene) is None
    result=parsed(agent,state,'confirm_grip')
    assert result['action_plan'].action_type=='assist_door'
    # A person's claim cannot substitute missing force/contact feedback.
    assert 'não' in agent.node_assist_door(result)['execution_result'].lower()
    assert session.context('alice',scene)['stage']=='awaiting_grip'
    measure(session,clock);result=parsed(agent,state,'confirm_grip')
    assert '?' in agent.node_assist_door(result)['execution_result']
    assert session.context('alice',scene)['stage']=='awaiting_consent'
    state['user_input']='Sim, pode puxar devagar.';result=parsed(agent,state,'authorize_pull')
    assert 'andamento' in agent.node_assist_door(result)['execution_result']
    assert session.tick(scene,travel_m=0.,opening_m=0.,clearance_ok=True,direction_ok=True)==.04


def test_stale_model_reply_cannot_authorize_after_sensor_fault():
    agent,state,scene,session,clock=setup();measure(session,clock)
    agent.node_assist_door(parsed(agent,state,'confirm_grip'))
    state['user_input']='Sim, pode puxar.';result=parsed(agent,state,'authorize_pull')
    session.observe(grip=False,force_n=1.,torque_nm=.1,hand_error_m=.01)
    assert 'mudou' in agent.node_assist_door(result)['execution_result']
    assert session.tick(scene,travel_m=0.,opening_m=0.,clearance_ok=True,direction_ok=True)==0.


@pytest.mark.parametrize('stage,choice',[('awaiting_grip','authorize_pull'),('awaiting_consent','confirm_grip')])
def test_model_cannot_select_a_tool_outside_the_current_stage(stage,choice):
    agent,state,scene,session,clock=setup();measure(session,clock)
    if stage=='awaiting_consent':agent.node_assist_door(parsed(agent,state,'confirm_grip'))
    assert parsed(agent,state,choice)['action_plan'].action_type=='chat'


def test_conversation_during_motion_allows_status_and_cancel_but_not_new_consent():
    agent,state,scene,session,clock=setup();measure(session,clock)
    agent.node_assist_door(parsed(agent,state,'confirm_grip'));state['conversation_only']=True
    state['user_input']='Pode puxar.'
    assert parsed(agent,state,'authorize_pull')['action_plan'].action_type=='chat'
    state['user_input']='Como está?'
    result=parsed(agent,state,'status');assert result['action_plan'].door_assistance=='status'
    state['user_input']='Cancele essa assistência.'
    result=parsed(agent,state,'cancel');agent.node_assist_door(result)
    assert session.context('alice',scene)['stage']=='interrupted'


def test_negated_grip_or_pull_vetoes_a_false_model_positive():
    agent,state,scene,session,clock=setup();measure(session,clock)
    state['user_input']='Ainda não estou segurando.'
    assert parsed(agent,state,'confirm_grip')['action_plan'].action_type=='chat'
    state['user_input']='Já estou segurando.';agent.node_assist_door(parsed(agent,state,'confirm_grip'))
    state['user_input']='Não puxe ainda.'
    assert parsed(agent,state,'authorize_pull')['action_plan'].action_type=='chat'


@pytest.mark.parametrize('text',[
    'Você conseguiria puxar?',
    'Sim, pode puxar?',
    'Se eu disser sim, pode puxar.',
    'Talvez possa começar esse trecho.',
    'Ela disse: "sim, pode puxar".',
])
def test_question_hypothesis_or_quoted_permission_cannot_start_traction(text):
    agent,state,scene,session,clock=setup();measure(session,clock)
    agent.node_assist_door(parsed(agent,state,'confirm_grip'))
    state['user_input']=text
    # The real graph must veto even a syntactically valid false positive.
    result=parsed(agent,state,'authorize_pull')
    assert result['action_plan'].action_type=='chat'
    assert session.context('alice',scene)['stage']=='awaiting_consent'
    assert session.tick(scene,travel_m=0.,opening_m=0.,clearance_ok=True,direction_ok=True)==0.
