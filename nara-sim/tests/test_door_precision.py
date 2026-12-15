"""Parameter acknowledgement must not substitute for measured configuration."""
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from rcl_interfaces.msg import ParameterValue, ParameterType

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src/smartwheelchair/scripts'))
from nara_navigation import NavigationService


def fixture(*, xy=.25, yaw=.2, apply=True, accepted=True):
    values = [ParameterValue(type=ParameterType.PARAMETER_DOUBLE, double_value=float(xy)),
              ParameterValue(type=ParameterType.PARAMETER_DOUBLE, double_value=float(yaw)),
              ParameterValue(type=ParameterType.PARAMETER_BOOL, bool_value=True),
              ParameterValue(type=ParameterType.PARAMETER_BOOL, bool_value=True)]
    node = SimpleNamespace(stop_requested=False, motion_epoch=4, destroy_client=Mock())
    nav = NavigationService.__new__(NavigationService)
    nav.node = node; nav.ns = '/noblenara/test'; nav.lock = threading.RLock(); nav.status = 'idle'
    setter_calls = []
    def call(request):
        if hasattr(request, 'names'):
            result = SimpleNamespace(values=values[:])
        else:
            setter_calls.append(request)
            if apply and accepted:
                for p in request.parameters:
                    index = ['goal_checker.xy_goal_tolerance', 'goal_checker.yaw_goal_tolerance',
                             'goal_checker.stateful', '.position_checker.stateful'].index(p.name)
                    values[index] = p.value
            result = SimpleNamespace(result=SimpleNamespace(successful=accepted, reason='rejected'))
        return SimpleNamespace(done=lambda: True, result=lambda: result)
    node.create_client = Mock(side_effect=lambda *args: SimpleNamespace(
        wait_for_service=lambda **kw: True, call_async=call))
    return nav, values, setter_calls


def test_success_ack_without_effect_is_not_confirmed_precision():
    nav, _, _ = fixture(apply=False)
    assert nav.ensure_door_precision(expected_epoch=4)[0] is False


@pytest.mark.parametrize('xy', [float('nan'), float('inf'), 0., -.01])
def test_invalid_tolerances_never_authorize_crossing(xy):
    nav, _, calls = fixture(xy=xy)
    assert nav.ensure_door_precision(expected_epoch=4)[0] is False
    assert calls == []


def test_real_readback_confirms_stricter_settings_and_cleans_clients():
    nav, values, calls = fixture()
    assert nav.ensure_door_precision(expected_epoch=4)[0] is True
    assert values[0].double_value == .02 and values[1].double_value == .03
    assert not values[2].bool_value and not values[3].bool_value
    assert len(calls) == 1
    assert nav.node.destroy_client.call_count == 2


def test_temporary_precision_restores_original_settings_even_when_stopped():
    nav, values, calls = fixture()
    assert nav.ensure_door_precision(expected_epoch=4)[0]
    nav.node.stop_requested = True
    assert nav.restore_door_precision()[0]
    assert values[0].double_value == .25 and values[1].double_value == .2
    assert values[2].bool_value and values[3].bool_value
    assert nav._door_precision_restore is None


def test_restoration_cannot_loosen_an_active_crossing():
    nav, values, calls = fixture()
    assert nav.ensure_door_precision(expected_epoch=4)[0]
    nav.status = 'navigating'
    assert nav.restore_door_precision()[0] is False
    assert values[0].double_value == .02 and len(calls) == 1


@pytest.mark.parametrize('condition', ['stop', 'epoch', 'active', 'rejected'])
def test_vetoes_do_not_confirm_precision(condition):
    nav, _, calls = fixture(accepted=condition != 'rejected')
    if condition == 'stop': nav.node.stop_requested = True
    if condition == 'epoch': nav.node.motion_epoch = 5
    if condition == 'active': nav.status = 'navigating'
    assert nav.ensure_door_precision(expected_epoch=4)[0] is False
    if condition != 'rejected': assert calls == []
