import sys,threading,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src/smartwheelchair/scripts'))
from nara_rgbd_mapping import MappingService
class VisionMappingTests(unittest.TestCase):
 def test_visible_object_is_not_assigned_to_camera_room_before_floor_association(self):
  from types import SimpleNamespace
  from unittest.mock import Mock
  from nara_rgbd_mapping import Observations
  service=MappingService.__new__(MappingService)
  service.lock=threading.RLock();service.generation=2;service.suspended=False
  service.fixed_frame='map';service.slam_poses={};service.closed_doors=Mock()
  objects=[{'id':'chair','semantic_status':'vlm_proposal'},
           {'id':'table','region_id':'room-b','place_association':'nearby_observed_floor'}]
  frame={'id':'view-1','region_id':'room-a','object_ids':['chair','table'],'independent_view':False}
  target_map=SimpleNamespace(objects=objects,lock=threading.RLock(),add_proposals=Mock(return_value=objects))
  memory=SimpleNamespace(keyframes=[frame],lock=threading.RLock(),
                         complete_frame=Mock(return_value=frame),persist=Mock())
  observations=Observations(room_type='desconhecido',description='Sala vista pelo vão.',objects=[],doors=[])
  service._perception_store({'generation':2,'model':'antigravity','packet':(None,None,None,None,15.,0.),
      'capture':{'region_id':'room-a'},'target_map':target_map,'memory':memory,'observations':observations,
      'proposals':[],'door_proposals':[],'encoded':b'captured-jpeg','keyframe_id':'view-1'})
  self.assertNotIn('region_id',objects[0])
  self.assertEqual(objects[0]['place_association'],'unknown')
  self.assertEqual(objects[0]['evidence_keyframe_id'],'view-1')
  self.assertEqual(objects[1]['region_id'],'room-b')

 def test_installed_advisor_keeps_native_camera_detail_with_normalized_boxes(self):
  import base64,cv2
  service=MappingService.__new__(MappingService);service.lock=threading.RLock();service.generation=2;service.suspended=False
  state={'generation':2,'model':'antigravity','packet':(np.zeros((480,640,3),np.uint8),np.ones((480,640)),np.eye(3),np.eye(4),15.,0)}
  answer={'room_type':'desconhecido','description':'Vista para inspeção.','objects':[],'doors':[]}
  def inspect(encoded):
   sent=cv2.imdecode(np.frombuffer(base64.b64decode(encoded),np.uint8),cv2.IMREAD_COLOR)
   self.assertEqual(sent.shape[:2],(480,640))
   return {'answer':answer,'provider':'antigravity-installed-acp','model':'test'}
  with patch.dict('os.environ',{'NARA_VLM_PROVIDER':'antigravity'}),patch('backend.agent.advisor_client.inspect_image',side_effect=inspect):
   service._extract_vlm(state)

 def test_unknown_room_category_and_larger_inventory_survive_both_visual_contracts(self):
  from backend.agent.visual_observation import VisualObservation
  from nara_rgbd_mapping import Observations,PlaceSummary
  objects=[{'label':f'equipamento observado {i}','bbox':[.05+i*.025,.2,.07+i*.025,.5]} for i in range(12)]
  answer={'room_type':'Clínica de fisioterapia','description':'Equipamentos distintos visíveis.',
          'objects':objects,'doors':[]}
  parsed=VisualObservation.model_validate(answer)
  stored=Observations.model_validate(parsed.model_dump())
  self.assertEqual(stored.room_type,'clinica_de_fisioterapia')
  self.assertEqual(len(stored.objects),12)
  summary=PlaceSummary.model_validate({'room_type':stored.room_type,'name':'Clínica de fisioterapia',
     'description':'Hipótese baseada em equipamentos observados em duas vistas.',
     'evidence_ids':['view-1','view-2'],'evidence_sufficient':True})
  self.assertEqual(summary.room_type,stored.room_type)

 def test_antigravity_normalized_boxes_keep_capture_and_do_not_use_local_model(self):
  service=MappingService.__new__(MappingService);service.lock=threading.RLock();service.generation=2;service.suspended=False
  state={'generation':2,'model':'qwen3.5:2b','packet':(np.zeros((48,64,3),np.uint8),np.ones((48,64)),np.eye(3),np.eye(4),15.,0)}
  answer={'room_type':'sala_de_aula','description':'Mesa e cadeiras observadas.','objects':[{'label':'mesa','bbox':[.1,.2,.8,.7]}],'doors':[]}
  with patch.dict('os.environ',{'NARA_VLM_PROVIDER':'antigravity'}),patch('backend.agent.advisor_client.inspect_image',return_value={'answer':answer,'provider':'antigravity-installed-acp','model':'gemini-3.8-flash-low'}),patch('nara_rgbd_mapping.requests.post',side_effect=AssertionError('local VLM should not run')):
   result=service._extract_vlm(state)
  self.assertEqual(result['proposals'][0]['bbox'],[.1,.2,.8,.7]);self.assertEqual(result['packet'][4],15.)
  self.assertEqual(result['output']['provider'],'antigravity-installed-acp')
