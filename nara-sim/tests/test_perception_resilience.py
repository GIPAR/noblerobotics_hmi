import sys, threading
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import requests
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src/smartwheelchair/scripts'))
from nara_object_detector import YoloXDetector
from nara_semantic_memory import SemanticMemory
from nara_exploration import ExplorationService, choose_viewpoint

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

def test_capture_survives_vlm_outage_and_keeps_its_original_region():
    from nara_rgbd_mapping import MappingService
    service=object.__new__(MappingService)
    service.lock=threading.RLock();service.generation=1;service.suspended=False
    service.status={};service.vlm_retry_after=0;service._associate=lambda a,b:False
    def outage(state):raise requests.exceptions.ConnectionError('offline')
    service._extract_vlm=outage
    memory=SemanticMemory()
    state={'generation':1,'memory':memory,'capture':{'x':1.,'y':2.,'yaw':0.,'frame_id':'map'},
           'packet':(np.zeros((48,64,3),np.uint8),None,None,None,12.,None),'model':'test'}
    service._perception_context(state)
    first=memory.keyframes[0];identifier=first['id'];region=first['region_id']
    assert first['analysis_status']=='pending' and memory.image(identifier)
    memory.add({'x':20.,'y':2.,'yaw':0.,'frame_id':'map'},
               {'room_type':'desconhecido','description':'new place'},[],'','test',13.,lambda a,b:False)
    service._perception_extract(state)
    assert state['analysis_status']=='detector_only' and service.status['vlm']['state']=='unavailable'
    result=memory.complete_frame(identifier,{'room_type':'desconhecido','description':state['observations'].description,
                                'analysis_status':state['analysis_status']},[],'test')
    assert len(memory.keyframes)==2 and result['region_id']==region
    assert result['pose']['x']==1. and result['stamp_s']==12.
    assert result['analysis_status']=='detector_only' and memory.image(identifier)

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
