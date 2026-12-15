"""Deterministic door dialogue, ±12° corridor side disambiguation, and router tests."""
import copy
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'nara-sim/src/smartwheelchair/scripts'))

from backend.agent.binary_router import classify_request
from backend.agent.context import _bearing_side
from backend.agent.door_dialogue import (
    DoorDialogues,
    DoorReference,
    door_options,
    question,
    resolve_door,
    side_label_pt,
    visible_door_report,
)
from backend.agent.intent import _prompt_safe_context, parse_robot_intent


class CorridorDoorDialogueTests(unittest.TestCase):
    def test_twelve_degree_corridor_threshold_separates_left_and_right_doors(self):
        # Corridor side doorways viewed from ~6-7 m ahead sit at ±13°..±15° bearing.
        corridor_doors = [
            {'id': 'corridor-left', 'bearing_deg': 13.5, 'distance_m': 6.4, 'state': 'opening_uncertain'},
            {'id': 'corridor-right', 'bearing_deg': -13.5, 'distance_m': 6.4, 'state': 'opening_uncertain'},
        ]
        self.assertEqual(_bearing_side(13.5), 'left')
        self.assertEqual(_bearing_side(-13.5), 'right')
        self.assertEqual(_bearing_side(11.9), 'front')
        self.assertEqual(_bearing_side(-11.9), 'front')

        opts = door_options(corridor_doors)
        self.assertEqual([(o['id'], o['side'], o['option']) for o in opts], [
            ('corridor-left', 'left', 1),
            ('corridor-right', 'right', 2),
        ])

        res_right = resolve_door(
            DoorReference(side='right', reference_text='direita'),
            {'visible_portals': corridor_doors},
            'atravesse a porta da direita',
        )
        self.assertEqual(res_right.target_id, 'corridor-right')

        res_left = resolve_door(
            DoorReference(side='left', reference_text='esquerda'),
            {'visible_portals': corridor_doors},
            'atravesse a porta da esquerda',
        )
        self.assertEqual(res_left.target_id, 'corridor-left')

    def test_opposite_half_plane_fallback_disambiguates_very_long_corridor_without_guessing_ties(self):
        # Two far corridor doorways at +9° and -9° (separated by 18° >= 12°).
        far_pair = [
            {'id': 'far-left', 'bearing_deg': 9.0, 'distance_m': 7.5, 'state': 'opening_uncertain'},
            {'id': 'far-right', 'bearing_deg': -9.0, 'distance_m': 7.5, 'state': 'opening_uncertain'},
        ]
        res_r = resolve_door(
            DoorReference(side='right', reference_text='direita'),
            {'visible_portals': far_pair},
            'a da direita',
        )
        self.assertEqual(res_r.target_id, 'far-right')
        res_l = resolve_door(
            DoorReference(side='left', reference_text='esquerda'),
            {'visible_portals': far_pair},
            'a da esquerda',
        )
        self.assertEqual(res_l.target_id, 'far-left')

        # Two doors on the SAME half-plane must NEVER guess silently.
        same_side = [
            {'id': 'far-r1', 'bearing_deg': -4.0, 'distance_m': 7.5},
            {'id': 'far-r2', 'bearing_deg': -11.0, 'distance_m': 6.0},
            {'id': 'far-l1', 'bearing_deg': 8.0, 'distance_m': 7.0},
        ]
        ambiguous = resolve_door(
            DoorReference(side='right', reference_text='direita'),
            {'visible_portals': same_side},
            'a da direita',
        )
        self.assertIsNone(ambiguous.target_id)

    def test_ordinal_and_bare_digit_replies_resolve_against_displayed_or_pending_list(self):
        doors = [
            {'id': 'd-left', 'bearing_deg': 20.0, 'distance_m': 4.8, 'state': 'opening_uncertain'},
            {'id': 'd-right', 'bearing_deg': -20.0, 'distance_m': 4.9, 'state': 'opening_uncertain'},
        ]
        opts = door_options(doors)
        ctx = {'visible_portals': doors, 'pending_door': {'options': opts, 'invalidated': False}}

        for utterance in ('2', '2°', '2ª', 'a segunda', 'vai na 2'):
            with self.subTest(utterance=utterance):
                res = resolve_door(DoorReference(option=2, reference_text=utterance), ctx, utterance)
                self.assertEqual(res.target_id, 'd-right')

        # Without a displayed or pending list, a bare number NEVER guesses detector order.
        no_list = resolve_door(DoorReference(option=2, reference_text='2'), {'visible_portals': doors}, '2')
        self.assertIsNone(no_list.target_id)

    def test_natural_ptbr_phrasing_and_singular_plural_agreement_without_jargon(self):
        self.assertEqual(side_label_pt('left'), 'à esquerda')
        self.assertEqual(side_label_pt('right'), 'à direita')
        self.assertEqual(side_label_pt('front'), 'à frente')

        empty_report = visible_door_report([])
        self.assertNotIn('batentes localizados', empty_report)
        self.assertIn('porta', empty_report.lower())

        one_report = visible_door_report([{'id': 'p1', 'bearing_deg': -22.0, 'distance_m': 4.8, 'state': 'opening_uncertain'}])
        self.assertIn('Vejo 1 porta:', one_report)
        self.assertNotIn('entradas/batentes', one_report)
        self.assertIn('à direita', one_report)
        self.assertIn('câmera e o LiDAR', one_report)

        two_report = visible_door_report([
            {'id': 'p1', 'bearing_deg': 22.0, 'distance_m': 4.8, 'state': 'opening_uncertain'},
            {'id': 'p2', 'bearing_deg': -22.0, 'distance_m': 4.8, 'state': 'open_measured'},
        ])
        self.assertIn('Vejo 2 portas:', two_report)
        self.assertNotIn('entradas/batentes', two_report)

        prompt = question(door_options([
            {'id': 'p1', 'bearing_deg': 22.0, 'distance_m': 4.8, 'state': 'opening_uncertain'},
            {'id': 'p2', 'bearing_deg': -22.0, 'distance_m': 4.8, 'state': 'closed_hypothesis'},
        ]))
        self.assertIn('Qual porta', prompt)
        self.assertIn('Vejo 2', prompt)
        self.assertIn('abertura ainda incerta', prompt)
        self.assertIn('parece fechada', prompt)

    def test_binary_router_and_prompt_safe_context_handle_bare_digits_and_strip_raw_coords(self):
        ok_resp = Mock()
        ok_resp.json.return_value = {'message': {'content': '1'}, 'done': True, 'eval_count': 1}
        with patch('backend.agent.binary_router.requests.post', return_value=ok_resp) as post:
            decision = classify_request('2', model='qwen2.5:3b', base_url='http://localhost:11434', pending=True)
        self.assertEqual(decision.value, 1)
        msgs = post.call_args.kwargs['json']['messages']
        self.assertTrue(any('Resposta: 2' in str(m.get('content', '')) for m in msgs))

        raw_ctx = {
            'visible_portals': [
                {
                    'id': 'jamb-1',
                    'side': 'right',
                    'distance_m': 4.8,
                    'bearing_deg': -22.0,
                    'state': 'opening_uncertain',
                    'x': 11.76,
                    'y': -1.79,
                    'yaw': 1.54,
                    'frame_id': 'map',
                    'frame_outline_3d': [[11.0, -1.8, 0.0]] * 4,
                    'aperture_intervals_m': [(-0.8, 0.8)],
                }
            ]
        }
        safe = _prompt_safe_context(raw_ctx)
        portal = safe['visible_portals'][0]
        self.assertEqual(portal['id'], 'jamb-1')
        self.assertEqual(portal['side'], 'right')
        for forbidden in ('x', 'y', 'yaw', 'frame_id', 'frame_outline_3d', 'aperture_intervals_m'):
            self.assertNotIn(forbidden, portal)

        # Bare '2' under pending_door dispatches directly to cross_door without calling binary router.
        doors = [
            {'id': 'door-l', 'bearing_deg': 20.0, 'distance_m': 4.0, 'state': 'opening_uncertain'},
            {'id': 'door-r', 'bearing_deg': -20.0, 'distance_m': 4.0, 'state': 'opening_uncertain'},
        ]
        pending_ctx = {
            'visible_portals': copy.deepcopy(doors),
            'pending_door': {'options': door_options(doors), 'invalidated': False},
        }
        sel_resp = Mock()
        sel_resp.json.return_value = {
            'message': {'content': json.dumps({'name': 'cross_door', 'arguments': {'side': 'unspecified', 'option': 2, 'anaphora': 'none', 'reference_text': '2'}})},
            'done': True,
        }
        with patch('backend.agent.intent.requests.post', return_value=sel_resp):
            parsed = parse_robot_intent('2', context=pending_ctx, binary_router=True)
        self.assertEqual(parsed.action.action_type, 'cross_door')
        self.assertEqual(parsed.action.target_id, 'door-r')


if __name__ == '__main__':
    unittest.main()
