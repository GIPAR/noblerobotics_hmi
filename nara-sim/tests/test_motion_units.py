import unittest
from backend.agent.units import linear_distance

class MotionUnitsTest(unittest.TestCase):
    def test_user_numbers_survive_typo_and_decimal(self):
        for text,expected in [('ande 5 metriosa para frente',5),('ande cinco metros',5),
                              ('ande 4m',4),('ande 1,5 metros',1.5),('recue 50 cm',.5),
                              ('ande para frente',1),('ande .5 m',.5)]:
            with self.subTest(text=text):self.assertEqual(linear_distance(text),expected)

    def test_unknown_units_and_multiple_instructions_never_default_to_one(self):
        for text in ['ande 5','ande 5 segundos','ande 40 metros','ande -5 metros',
                     'ande 5 metros e volte 2 metros','ande 0 metros','ande quarenta metros']:
            with self.subTest(text=text),self.assertRaises(ValueError):linear_distance(text)
