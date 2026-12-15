import sys
import tempfile
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src/smartwheelchair/scripts'))
from nara_semantic_memory import SemanticMemory

class SemanticMemoryTest(unittest.TestCase):
    def test_inflight_summary_rejects_evidence_updated_after_request(self):
        m=SemanticMemory()
        for x in (0,.7,1.4):self.add(m,x)
        region=m.snapshot()['regions'][0]
        request=m.summary_input(region['id'])
        first=request['observations'][0]['id']
        m.complete_frame(first,{'room_type':'sala_de_aula','description':'A imagem foi reavaliada e mostra um armário.',
                                'visible_labels':['armário']},[],'new-model')
        stale={'room_type':'sala_de_aula','name':'Sala de aula','description':'Resumo antigo de mesas.',
               'evidence_ids':[first,request['observations'][1]['id']],'evidence_sufficient':True}
        self.assertFalse(m.apply_summary(request,stale,'test'))
        self.assertNotEqual(m.snapshot()['regions'][0].get('description'),'Resumo antigo de mesas.')

    def test_reanalysed_summary_evidence_invalidates_stored_summary(self):
        m=SemanticMemory()
        for x in (0,.7,1.4):self.add(m,x)
        region=m.snapshot()['regions'][0]
        request=m.summary_input(region['id']);first=request['observations'][0]['id']
        summary={'room_type':'sala_de_aula','name':'Sala de aula','description':'Resumo antigo de mesas.',
                 'evidence_ids':[first,request['observations'][1]['id']],'evidence_sufficient':True}
        self.assertTrue(m.apply_summary(request,summary,'test'))
        m.complete_frame(first,{'room_type':'sala_de_aula','description':'A imagem foi reavaliada e mostra um armário.',
                                'visible_labels':['armário']},[],'new-model')
        after=m.snapshot()['regions'][0]
        self.assertFalse(after.get('summary_evidence_sufficient',False))
        self.assertNotEqual(after.get('description'),'Resumo antigo de mesas.')
        self.assertIsNotNone(m.summary_input(region['id']))

    def test_reanalysis_of_uncited_input_invalidates_summary(self):
        m=SemanticMemory()
        for x in (0,.7,1.4):self.add(m,x)
        region=m.snapshot()['regions'][0];request=m.summary_input(region['id'])
        ids=[item['id'] for item in request['observations']]
        summary={'room_type':'sala_de_aula','name':'Sala de aula','description':'Resumo antigo.',
                 'evidence_ids':ids[:2],'evidence_sufficient':True}
        self.assertTrue(m.apply_summary(request,summary,'test'))
        m.complete_frame(ids[2],{'room_type':'sala_de_aula','description':'Outra análise.',
                                 'visible_labels':[]},[],'new-model')
        self.assertFalse(m.snapshot()['regions'][0].get('summary_evidence_sufficient',False))

    def test_new_observation_does_not_reject_unchanged_inflight_summary(self):
        m=SemanticMemory()
        for x in (0,.7,1.4):self.add(m,x)
        region=m.snapshot()['regions'][0];request=m.summary_input(region['id'])
        self.add(m,2.1)
        summary={'room_type':'sala_de_aula','name':'Sala de aula','description':'Resumo das vistas iniciais.',
                 'evidence_ids':[o['id'] for o in request['observations'][:2]],'evidence_sufficient':True}
        self.assertTrue(m.apply_summary(request,summary,'test'))
        self.assertIsNotNone(m.summary_input(region['id']))

    def test_unseen_room_category_keeps_multiview_evidence_and_persists(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'observations.json';m=SemanticMemory(path)
            for x in (0,.7,1.4):self.add(m,x,room='clinica_de_fisioterapia')
            region=m.snapshot()['regions'][0]
            request=m.summary_input(region['id'])
            self.assertTrue(m.apply_summary(request,{'room_type':'clinica_de_fisioterapia',
                'name':'Clínica de fisioterapia','description':'Equipamentos em vistas independentes.',
                'evidence_ids':region['keyframe_ids'][:2],'evidence_sufficient':True},'test'))
            restored=SemanticMemory(path,autoload=True).snapshot()['regions'][0]
            self.assertEqual(restored['room_type'],'clinica_de_fisioterapia')
            self.assertEqual(restored['name'],'Clínica de fisioterapia')
            self.assertEqual(restored['accessibility'],'unknown')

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

    def test_codirectional_views_cannot_allow_exit_and_include_angular_evidence(self):
        import math
        from nara_visit_memory import VisitMemory

        m = VisitMemory()
        for idx, (x, yaw_deg) in enumerate([(0.0, 0.0), (0.8, 3.0)], start=1):
            m.add(
                {'x': x, 'y': 0.0, 'yaw': math.radians(yaw_deg), 'frame_id': 'map',
                 'stamp_s': float(idx), 'visibility': {'origin': [x, 0.0], 'heading_rad': math.radians(yaw_deg), 'ends': []}},
                {'room_type': 'sala', 'description': 'Mesas visíveis.', 'visible_labels': ['mesa']},
                [], '', 'test', float(idx),
            )
        request = m.summary_input(m.origin_region)
        self.assertIsNotNone(request)
        self.assertIn('angular_evidence', request)
        self.assertEqual(request['distinct_heading_bins'], 1)
        self.assertAlmostEqual(request['angular_coverage_ratio'], round(1 / 6, 4))
        self.assertLess(request['angular_evidence']['yaw_span_deg'], 5.0)
        self.assertTrue(all('heading_deg' in obs for obs in request['observations']))

        summary = {
            'room_type': 'sala', 'name': 'Sala observada', 'description': 'Mesas visíveis.',
            'evidence_ids': [obs['id'] for obs in request['observations']],
            'evidence_sufficient': True, 'exploration_action': 'allow_exit',
        }
        self.assertTrue(m.apply_summary(request, summary, 'llm'))
        region = m.snapshot()['regions'][0]
        # Provisional room name is kept, but narrow angular coverage blocks allow_exit.
        self.assertEqual(region['name'], 'Sala observada')
        self.assertEqual(region['exploration_action'], 'inspect_more')
        self.assertTrue(region['summary_angular_gate_applied'])
        self.assertEqual(region['distinct_heading_bins'], 1)

        # Adding a view rotated by 90 deg unlocks allow_exit cleanly.
        m.add(
            {'x': 0.8, 'y': 0.0, 'yaw': math.pi / 2, 'frame_id': 'map',
             'stamp_s': 3.0, 'visibility': {'origin': [0.8, 0.0], 'heading_rad': math.pi / 2, 'ends': []}},
            {'room_type': 'sala', 'description': 'Outra parede com cadeiras.', 'visible_labels': ['cadeira']},
            [], '', 'test', 3.0,
        )
        request2 = m.summary_input(m.origin_region)
        self.assertGreaterEqual(request2['distinct_heading_bins'], 2)
        self.assertGreaterEqual(request2['angular_evidence']['yaw_span_deg'], 45.0)
        summary2 = {
            'room_type': 'sala', 'name': 'Sala observada', 'description': 'Vistas em ângulos distintos.',
            'evidence_ids': [request2['observations'][0]['id'], request2['observations'][-1]['id']],
            'evidence_sufficient': True, 'exploration_action': 'allow_exit',
        }
        self.assertTrue(m.apply_summary(request2, summary2, 'llm'))
        region2 = m.snapshot()['regions'][0]
        self.assertEqual(region2['exploration_action'], 'allow_exit')
        self.assertFalse(region2['summary_angular_gate_applied'])

    def test_summary_input_subsamples_over_20_views_by_angular_sector(self):
        import math

        m = SemanticMemory()
        # 22 views in sector 0 plus 2 rare views in opposite sectors.
        for i in range(22):
            self.add(m, x=float(i) * 0.7, yaw=0.0, room='sala')
        self.add(m, x=16.0, yaw=math.pi / 2, room='sala')
        self.add(m, x=17.0, yaw=-math.pi / 2, room='sala')
        request = m.summary_input('region-1')
        self.assertEqual(len(request['observations']), 20)
        headings = {obs['heading_deg'] for obs in request['observations']}
        self.assertIn(90.0, headings)
        self.assertIn(-90.0, headings)
        self.assertEqual(request['distinct_heading_bins'], 3)
