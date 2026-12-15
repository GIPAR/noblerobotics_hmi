"""Interpretation boundary: model references must resolve to measured objects."""
import unittest
from unittest.mock import patch
from tools.test_intent_parser import response
from backend.agent.intent import parse_robot_intent


class LandmarkReferenceTests(unittest.TestCase):
    context = {'landmarks': [
        {'id': 'a', 'label': 'mesa', 'bearing_deg': 35., 'distance_m': 2.1},
        {'id': 'b', 'label': 'mesa', 'bearing_deg': -30., 'distance_m': 3.2},
    ]}

    def parse(self, text, arguments, context=None):
        with patch('backend.agent.intent.requests.post', return_value=response('navigate_to_landmark', arguments)):
            return parse_robot_intent(text, context=self.context if context is None else context, binary_router=False)

    def test_unspecified_table_never_silently_selects_one(self):
        result = self.parse('me leve até a mesa', {'label': 'mesa'})
        self.assertEqual(result.action.action_type, 'chat')
        self.assertIn('Qual', result.action.explanation)
        self.assertIsNone(result.action.target_id)

    def test_only_observed_aliases_can_resolve_a_shared_geometric_landmark(self):
        context={'landmarks':[{'id':'a','label':'banco','label_aliases':['banco','mesa'],
            'label_conflict':True,'affordance':'table_approach'}]}
        result=self.parse('me leve até a mesa',{'label':'mesa'},context)
        self.assertEqual(result.action.target_id,'a')
        context['landmarks'][0]['label_aliases']=['banco']
        self.assertIsNone(self.parse('me leve até a mesa',{'label':'mesa'},context).action.target_id)

    def test_side_and_proximity_select_observed_id(self):
        for text, args, expected in [
            ('me leve à mesa da direita', {'label': 'mesa', 'side': 'right'}, 'b'),
            ('vá à mesa mais próxima', {'label': 'mesa', 'proximity': 'nearest'}, 'a'),
            ('quero ir para a mesa da esquerda onde não tem cadeira', {'label': 'mesa', 'side': 'left'}, 'a'),
        ]:
            with self.subTest(text=text):
                result = self.parse(text, args)
                self.assertEqual((result.action.action_type, result.action.target_id), ('navigate_to_landmark', expected))

    def test_hallucinated_side_and_id_do_not_choose_table(self):
        for args in [{'label': 'mesa', 'side': 'right'}, {'target_id': 'b'}, {'label': 'mesa', 'side': 'right', 'x': 25.}]:
            result = self.parse('vá até a mesa', args)
            self.assertEqual(result.action.action_type, 'chat')
            self.assertIsNone(result.action.target_id)

    def test_missing_geometry_and_distance_ties_require_clarification(self):
        contexts = [
            {'landmarks': [{'id': 'a', 'label': 'mesa'}, {'id': 'b', 'label': 'mesa'}]},
            {'landmarks': [{**self.context['landmarks'][0], 'distance_m': 2.1}, {**self.context['landmarks'][1], 'distance_m': 2.2}]},
        ]
        for ctx in contexts:
            self.assertEqual(self.parse('vá à mesa mais próxima', {'label': 'mesa', 'proximity': 'nearest'}, ctx).action.action_type, 'chat')

    def test_negated_action_still_vetoed_with_object_condition(self):
        result = self.parse('não vá à mesa da direita onde não tem cadeira', {'label': 'mesa', 'side': 'right'})
        self.assertEqual(result.action.action_type, 'chat')
        self.assertIsNone(result.action.target_id)

    def test_negation_in_room_description_does_not_cancel_crossing(self):
        with patch('backend.agent.intent.requests.post', return_value=response('cross_door', {'side': 'right'})):
            ctx = {'visible_portals': [{'id': 'door-b', 'bearing_deg': -30., 'distance_m': 2.}]}
            result = parse_robot_intent('entre na sala da direita onde não tem cadeira', context=ctx, binary_router=False)
            self.assertEqual(result.action.target_id, 'door-b')


if __name__ == '__main__':
    unittest.main()
