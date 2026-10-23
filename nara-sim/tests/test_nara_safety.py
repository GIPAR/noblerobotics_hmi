import unittest
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src/smartwheelchair/scripts'))
from nara_safety import swept_collision

class SafetyTests(unittest.TestCase):
    def test_front_overhang(self):
        self.assertTrue(swept_collision([[1.25,0]],.25,0))
    def test_reverse(self):
        self.assertTrue(swept_collision([[-.45,0]],-.15,0))
        self.assertFalse(swept_collision([[-2,0]],-.15,0))
    def test_rotation_front_corner(self):
        self.assertTrue(swept_collision([[.83,.70]],0,.5))
    def test_clear_space(self):
        self.assertFalse(swept_collision([[3,0],[0,3]],.25,.3))
    def test_non_finite(self):
        self.assertTrue(swept_collision([],float('nan'),0))
        self.assertTrue(swept_collision([[float('nan'),0]],.25,0))
