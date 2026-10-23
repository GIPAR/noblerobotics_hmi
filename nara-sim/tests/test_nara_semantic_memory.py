import sys
import tempfile
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src/smartwheelchair/scripts'))
from nara_semantic_memory import SemanticMemory

class SemanticMemoryTest(unittest.TestCase):
    def add(self,memory,x=0,yaw=0,room='sala_de_aula',associate=lambda a,b:True):
        return memory.add({'x':x,'y':0,'yaw':yaw,'frame_id':'odom'},
            {'room_type':room,'description':'Mesas e cadeiras visíveis','visible_labels':['mesa','cadeira']},
            [],'YWJj','model',10,associate)

    def test_same_view_does_not_become_multi_view_consensus(self):
        m=SemanticMemory()
        for _ in range(4):self.add(m)
        region=m.snapshot()['regions'][0]
        self.assertEqual(region['independent_views'],1)
        self.assertNotEqual(region['status'],'multi_view_hypothesis')

    def test_three_distinct_views_support_hypothesis_not_accessibility(self):
        m=SemanticMemory()
        for x in (0,.7,1.4):self.add(m,x)
        region=m.snapshot()['regions'][0]
        self.assertEqual(region['status'],'multi_view_hypothesis')
        self.assertEqual(region['accessibility'],'unknown')
        self.assertEqual(region['labels'],['mesa','cadeira'])

    def test_conflicting_classes_are_not_confirmed(self):
        m=SemanticMemory()
        for x,room in zip((0,.7,1.4),('sala_de_aula','corredor','laboratorio')):self.add(m,x,room=room)
        self.assertNotEqual(m.snapshot()['regions'][0]['status'],'multi_view_hypothesis')

    def test_nearby_views_separated_by_wall_stay_in_different_regions(self):
        m=SemanticMemory();self.add(m)
        self.add(m,.7,associate=lambda a,b:False)
        self.assertEqual(len(m.snapshot()['regions']),2)

    def test_pose_and_image_are_saved_as_capture_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            m=SemanticMemory(Path(directory)/'observations.json');frame=self.add(m,.7)
            self.assertEqual(frame['pose']['x'],.7)
            self.assertEqual(m.image(frame['id']),'YWJj')
            self.assertTrue((Path(directory)/'observations.json').exists())
            self.assertNotIn('image',m.snapshot()['keyframes'][0])
