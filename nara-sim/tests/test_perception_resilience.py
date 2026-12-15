import sys, threading
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
import requests
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src/smartwheelchair/scripts'))
from nara_object_detector import YoloXDetector
from nara_semantic_memory import SemanticMemory
from nara_exploration import ExplorationService, choose_viewpoint


@pytest.mark.parametrize('crop_available', [True, False])
@pytest.mark.parametrize('neighbor_bbox', [[.1, .2, .2, .3], [.30, .36, .39, .61], [.30, .36, .41, .61]])
def test_overlapping_room_observation_requires_a_new_box_for_the_object(monkeypatch, crop_available, neighbor_bbox):
    from nara_rgbd_mapping import MappingService
    import json
    from unittest.mock import Mock

    monkeypatch.setenv('NARA_VLM_PROVIDER', 'ollama')
    scene = Mock()
    scene.json.return_value = {'message': {'content': json.dumps({
        'room_type': 'sala', 'description': 'Uma cadeira junto a uma mesa.',
        'objects': [
            {'label': 'mesa', 'bbox': [250, 200, 850, 900]},
            {'label': 'cadeira', 'bbox': [400, 350, 600, 650]},
        ],
        'doors': [],
    })}}
    crop = Mock()
    crop.json.return_value = {'message': {'content': json.dumps({'objects': [
        {'label': 'cadeira', 'bbox': [250, 240, 510, 720]},
        {'label': 'mesa', 'bbox': [0, 0, 1000, 1000]},
    ]})}}
    http = Mock(side_effect=[scene, crop if crop_available else requests.Timeout()])
    monkeypatch.setattr('nara_rgbd_mapping.requests.post', http)

    service = object.__new__(MappingService)
    service.lock = threading.RLock()
    service.status = {}
    service.generation = 1
    service.suspended = False
    service.vlm_retry_after = 0.
    depth = np.full((120, 160), 1.2)
    rgb = np.zeros((120, 160, 3), dtype=np.uint8)
    k = np.array([[80., 0, 80], [0, 80., 60], [0, 0, 1.]])
    tf = np.diag([1., -1., -1., 1.])
    tf[2, 3] = 2.
    detector = {'label': 'cadeira', 'bbox': neighbor_bbox, 'source': 'detector'}
    state = {'generation': 1, 'model': 'qwen3.5:2b', 'packet': (rgb, depth, k, tf, 12., None),
             'capture': {'inspection_kind': 'room_entry'}, 'detector_proposals': [detector]}

    service._perception_extract(state)

    assert http.call_count == 2
    assert state['observations'].description == 'Uma cadeira junto a uma mesa.'
    assert state['analysis_status'] == 'done'
    assert state['proposals'][0] == detector
    assert state['proposals'][1]['label'] == 'mesa'
    assert len(state['proposals']) == (3 if crop_available else 2)
    if neighbor_bbox[2] == .39:
        # A second chair lies in the left padding, outside the target's box.
        assert state['object_refinement']['bbox'][0] >= .39
        assert state['object_refinement']['bbox'][0] <= .4
    if crop_available:
        refined = state['proposals'][2]
        assert refined['label'] == 'cadeira'
        assert refined['bbox'] != [.4, .35, .6, .65]
        original_crop = neighbor_bbox[2] != .39
        assert refined['bbox'][1] == pytest.approx(.425111111)
        assert refined['bbox'][3] == pytest.approx(.686444444)
        if original_crop:
            assert refined['bbox'] == pytest.approx([.3390625, .425111111, .4641875, .686444444])
        else:
            assert .39 <= refined['bbox'][0] < refined['bbox'][2] <= .7

def test_detector_decodes_and_suppresses_duplicate_boxes():
    detector=YoloXDetector()
    output=np.zeros((1,8400,85),np.float32)
    for index in (0,1):
        output[0,index,:4]=[10-index,10,np.log(10),np.log(10)]
        output[0,index,4]=.9;output[0,index,5+56]=.9
    boxes=detector.decode(output,640,480,1.)
    assert len(boxes)==1 and boxes[0]['label']=='cadeira'
    assert boxes[0]['source']=='detector'
    assert np.allclose(boxes[0]['bbox'],[40/640,40/480,120/640,120/480])

def test_missing_detector_is_explicit_not_a_false_success(tmp_path):
    detector=YoloXDetector(tmp_path/'missing.onnx')
    assert detector.detect(np.zeros((32,32,3),np.uint8))==[]
    assert detector.status['state']=='unavailable'

def test_capture_survives_vlm_outage_and_keeps_its_original_region(tmp_path):
    from nara_rgbd_mapping import MappingService
    from nara_map_store import MapStore
    service=object.__new__(MappingService)
    service.lock=threading.RLock();service.generation=1;service.suspended=False
    service.status={};service.vlm_retry_after=0;service._associate=lambda a,b:False
    service.store=MapStore(tmp_path,'map',tmp_path/'unknown.world')
    def outage(state):raise requests.exceptions.ConnectionError('offline')
    service._extract_vlm=outage
    memory=SemanticMemory()
    state={'generation':1,'memory':memory,'capture':{'x':1.,'y':2.,'yaw':0.,'frame_id':'map'},
           'packet':(np.zeros((48,64,3),np.uint8),np.ones((48,64),np.float32),np.eye(3),np.eye(4),12.,None),'model':'test'}
    service._perception_context(state)
    first=memory.keyframes[0];identifier=first['id'];region=first['region_id']
    assert first['analysis_status']=='pending' and memory.image(identifier)
    assert first['sensor_archive']['status']=='stored'
    memory.add({'x':20.,'y':2.,'yaw':0.,'frame_id':'map'},
               {'room_type':'desconhecido','description':'new place'},[],'','test',13.,lambda a,b:False)
    service._perception_extract(state)
    assert state['analysis_status']=='detector_only' and service.status['vlm']['state']=='unavailable'
    result=memory.complete_frame(identifier,{'room_type':'desconhecido','description':state['observations'].description,
                                'analysis_status':state['analysis_status']},[],'test')
    assert len(memory.keyframes)==2 and result['region_id']==region
    assert result['pose']['x']==1. and result['stamp_s']==12.
    assert result['analysis_status']=='detector_only' and memory.image(identifier)

@pytest.mark.parametrize('status', [503, 429])
def test_room_entry_uses_local_vlm_on_same_capture_when_advisor_is_unavailable(tmp_path, monkeypatch, status):
    import base64
    import json
    import time
    from unittest.mock import Mock

    import cv2
    from backend.agent import advisor_client
    from nara_map_store import MapStore
    from nara_rgbd_mapping import MappingService

    monkeypatch.setenv('NARA_VLM_PROVIDER', 'antigravity')
    unavailable = requests.Response()
    unavailable.status_code = status
    if status == 429:
        unavailable.headers['Retry-After'] = '300'
    advisor = Mock(side_effect=requests.HTTPError('advisor unavailable', response=unavailable))
    monkeypatch.setattr(advisor_client, 'inspect_image', advisor)
    local = Mock()
    local.json.return_value = {'message': {'content': json.dumps({
        'room_type': 'sala_de_espera', 'description': 'Cadeiras ao lado de uma passagem.',
        'objects': [{'label': 'cadeira', 'bbox': [100, 200, 400, 700]}], 'doors': []})}}
    ollama = Mock(return_value=local)
    monkeypatch.setattr('nara_rgbd_mapping.requests.post', ollama)

    service = MappingService.__new__(MappingService)
    service.lock = threading.RLock()
    service.generation = 1
    service.suspended = False
    service.status = {}
    service.vlm_retry_after = 0.
    service._associate = lambda *_: False
    service.store = MapStore(tmp_path, 'map', tmp_path / 'unknown.world')
    memory = SemanticMemory()
    image = np.full((480, 640, 3), 53, dtype=np.uint8)
    packet = (image, np.ones(image.shape[:2], dtype=np.float32), np.eye(3), np.eye(4), 12., time.monotonic())
    capture = {'x': 1., 'y': 2., 'yaw': 0., 'frame_id': 'map',
               'inspection_kind': 'room_entry', 'entry_event_id': 'entry-1'}
    state = {'generation': 1, 'memory': memory, 'capture': capture, 'packet': packet, 'model': 'qwen3.5:2b'}
    service._perception_context(state)
    initial = memory.keyframes[0]
    next_frame = memory.add({'x': 20., 'y': 2., 'yaw': 0., 'frame_id': 'map'},
                            {'room_type': 'desconhecido', 'description': 'Outro lugar'},
                            [], '', 'test', 13., service._associate)
    assert next_frame['region_id'] != initial['region_id']

    service._perception_extract(state)

    assert state['analysis_status'] == 'done'
    assert state['output']['provider'] == 'ollama'
    assert state['model'] == 'qwen3.5:2b'
    assert state['proposals'][0]['bbox'] == [.1, .2, .4, .7]
    assert state['keyframe_id'] == initial['id']
    assert state['region_id'] == initial['region_id']
    assert state['capture']['entry_event_id'] == 'entry-1'
    assert state['packet'] is packet
    sent = ollama.call_args.kwargs['json']['messages'][0]['images'][0]
    local_image = cv2.imdecode(np.frombuffer(base64.b64decode(sent), np.uint8), cv2.IMREAD_COLOR)
    assert tuple(local_image.shape) == (360, 480, 3) and (local_image == 53).all()
    assert service.vlm_retry_after == 0.
    if status == 429:
        assert service.advisor_backoff[0] > time.monotonic() + 295.
        assert 'Cota visual' in service.status['vlm']['advisor_error']

    following = {**state, 'capture': {**capture, 'inspection_kind': 'room_inspection'}}
    service._perception_extract(following)
    assert following['analysis_status'] == 'done'
    assert advisor.call_count == 1
    assert ollama.call_count == 2

    focused = {**state, 'capture': {'inspection_kind': 'requested_door_handle'}}
    service._perception_extract(focused)
    assert focused['analysis_status'] == 'detector_only'
    assert focused['door_proposals'] == []
    assert advisor.call_count == 2
    assert ollama.call_count == 2

def test_coverage_counts_cell_entries_not_stationary_samples():
    service=ExplorationService(SimpleNamespace(),lambda:'test')
    for p in [(0,0,0)]*10+[(1,0,0),(2,0,0),(1,0,0)]:service.record_pose(p)
    assert service.state['unique_trajectory_cells']==3
    assert service.state['revisit_entries']==1
    assert service.state['cell_entries']==4
    assert len(service.visited)==4

def test_survey_does_not_repeat_fully_traversed_area():
    grid=np.zeros((100,100),np.int16)
    visited=[(float(x),float(y)) for x in np.arange(-5,5,.5) for y in np.arange(-5,5,.5)]
    goal,_=choose_viewpoint(grid,{'origin':[-5,-5],'resolution':.1},(0,0,0),visited)
    assert goal is None

def make_corridor():
    memory=SemanticMemory()
    for x in (0.,.8,1.6):
        memory.add({'x':x,'y':0.,'yaw':0.,'frame_id':'map'},
            {'room_type':'corredor','description':'Passagem entre paredes'},[],'','test',x,lambda a,b:True)
    return memory

def test_summary_accepts_new_views_but_not_reassigned_evidence():
    summary={'room_type':'corredor','name':'Corredor','description':'Passagem entre paredes',
             'evidence_ids':['view-1','view-2'],'evidence_sufficient':True}
    memory=make_corridor();request=memory.summary_input('region-1')
    memory.add({'x':2.4,'y':0.,'yaw':0.,'frame_id':'map'},
        {'room_type':'corredor','description':'Outra vista'},[],'','test',4.,lambda a,b:True)
    assert memory.apply_summary(request,summary,'llm')
    memory.keyframes[0]['region_id']='region-2'
    assert not memory.apply_summary(request,summary,'llm')

def test_pending_captures_are_not_counted_as_analyzed_evidence():
    memory=make_corridor()
    for frame in memory.keyframes:frame['analysis_status']='pending'
    assert memory.summary_input('region-1') is None


def test_handle_inspection_skips_room_detector_but_regular_survey_keeps_it():
    from nara_rgbd_mapping import MappingService
    from unittest.mock import Mock
    service=object.__new__(MappingService)
    service.lock=threading.RLock();service.generation=1;service.suspended=False;service.status={}
    proposal={'label':'cadeira','bbox':[.1,.1,.4,.4],'source':'detector'}
    service.object_detector=SimpleNamespace(detect=Mock(return_value=[proposal]),status={'state':'ready'})
    image=np.zeros((48,64,3),np.uint8)
    for capture in [{'inspection_kind':'requested_door_handle'},{'jamb_target_region':{'bbox':[.1,.1,.8,.9]}}]:
        state={'generation':1,'capture':capture,'packet':(image,)}
        result=service._perception_detect(state)
        assert result['detector_proposals']==[]
        service.object_detector.detect.assert_not_called()
        assert result['detector_scope']=='skipped_door_detail'
    state={'generation':1,'capture':{'inspection_kind':'room_inspection'},'packet':(image,)}
    assert service._perception_detect(state)['detector_proposals']==[proposal]
    service.object_detector.detect.assert_called_once_with(image)
    assert service.status['object_detector']=={'state':'ready'}
