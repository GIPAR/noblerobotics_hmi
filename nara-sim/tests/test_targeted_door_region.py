"""A depth-corroborated crop asks a question; never answers it or grants motion."""
import sys,copy
from pathlib import Path
from unittest.mock import Mock
import numpy as np
import pytest
sys.path[:0]=[str(Path(__file__).resolve().parents[2]),str(Path(__file__).resolve().parents[1]/'src/smartwheelchair/scripts')]
from nara_closed_doors import ClosedDoorObservations
from backend.agent.door_detail import inspect_door_region
from backend.agent.visual_observation import VisualDoorRegion


@pytest.mark.parametrize(('field','target_id'), [('door_candidates','jamb-selected'), ('doors','portal-1')])
def test_uncertain_jamb_request_freezes_target_pixels_and_refuses_missing_geometry(field,target_id):
    from test_handle_observation_mission import fixture as service_fixture
    from unittest.mock import patch
    from backend.agent.door_detail import selected_jamb_region
    import time
    service,packet,capture=service_fixture();now=time.monotonic()
    # Camera optical projection of two vertical supports in the measured plane.
    outline=[[2.,.8,0.],[2.,.8,2.4],[2.,-.8,2.4],[2.,-.8,0.]]
    door={'id':target_id,'frame_id':'test/map','frame_outline_3d':outline}
    service.detection_frames=[{'received_at':now,field:[door]}]
    region=selected_jamb_region(service.detection_frames,packet,target_id,'test/map',now)
    assert region and region['capture_stamp_s']==packet[4]
    with patch.dict('os.environ',{'NARA_AI_ENABLED':'1'}):
        assert service.request_event('requested_door','selected',target_id=target_id)
        event=service.events.take();frozen=event['payload'][1]['jamb_target_region']
        assert frozen['prior_observation_id']==target_id
        service.detection_frames[0][field][0]['id']='different-jamb'
        assert frozen['prior_observation_id']==target_id
        assert 'handle_target_id' not in event['payload'][1]
        assert not service.request_event('requested_door','missing',target_id='missing')
    assert selected_jamb_region(service.detection_frames,packet,'different-jamb','other-map',now) is None
    assert selected_jamb_region(service.detection_frames,packet,'different-jamb','test/map',now+5.) is None


@pytest.mark.parametrize('leaf_state', ['unknown', 'closed'])
def test_selected_jamb_uses_focused_questions_bound_to_that_capture(leaf_state):
    from unittest.mock import patch
    from nara_rgbd_mapping import MappingService
    import threading
    _,packet,capture=fixture()
    service=MappingService.__new__(MappingService);service.lock=threading.RLock();service._check_generation=Mock()
    region={'bbox':[.2,.1,.8,.9],'prior_observation_id':'jamb-selected','proposal_origin':'current_rgbd_jamb',
            'capture_stamp_s':packet[4],'frame_id':'map'}
    state={'packet':packet,'capture':{**capture,'jamb_target_region':region},'model':'antigravity'}
    tasks=[]
    def inspect(image,*,task='scene',context_image_base64=None):
        tasks.append(task)
        if task=='scene':return {'provider':'test','model':'visual','answer':{'room_type':'desconhecido',
            'description':'Cena ampla.','objects':[],'doors':[]}}
        if task == 'door_handle':
            return {'answer':{'candidate':'uncertain','handle_bbox':None,'description':'Puxador não confirmado.'}}
        return {'answer':{'candidate':'door','bbox':[.1,.1,.9,.9],'state':leaf_state,'kind':'glass_sliding',
                         'description':'Vidro possível; abertura incerta.'}}
    with patch.dict('os.environ',{'NARA_VLM_PROVIDER':'antigravity'}),patch('backend.agent.advisor_client.inspect_image',side_effect=inspect):
        state['capture']['inspection_kind']='requested_door'
        service._extract_vlm(state)
        assert tasks==(['door_region','door_handle'] if leaf_state=='closed' else ['door_region'])
        assert state['door_proposals'][0]['prior_observation_id']=='jamb-selected'
        assert state['door_proposals'][0]['handle_bbox'] is None
        assert state['output']['target_region_detail']['classification']['state']==leaf_state
        state['capture']['jamb_target_region']['capture_stamp_s']-=1
        with pytest.raises(ValueError,match='does not belong'):
            service._extract_vlm(state)


def fixture():
    depth=np.full((120,160),2.);k=np.array([[80.,0,80],[0,80.,60],[0,0,1.]])
    tf=np.array([[0.,0,1.,0],[-1.,0,0,0],[0,-1.,0,1.2],[0,0,0,1.]])
    packet=(np.zeros((120,160,3),np.uint8),depth,k,tf,10.,10.)
    capture={'x':0.,'y':0.,'yaw':0.,'frame_id':'map'}
    memory=ClosedDoorObservations(clock=lambda:11.)
    memory.add([{'bbox':[.2,.1,.8,.9],'state':'unknown','kind':'unknown'}],packet,capture,'initial')
    return memory,packet,capture


def test_focused_handle_does_not_replace_an_established_position_with_a_displaced_box():
    from nara_handle_approach import resolve_handle_reference

    memory, packet, capture = fixture()
    target = memory.snapshot()[0]['id']
    proposal = {'bbox': [.2, .1, .8, .9], 'state': 'unknown', 'kind': 'unknown',
                'handle_evaluation': 'pull_handle', 'handle_only': True}
    now = [11.]
    memory.clock = lambda: now[0]

    def observe(column, stamp, name):
        depth = packet[1].copy()
        depth[48:66, column:column + 4] = 1.86
        bbox = [column / 160, 48 / 120, (column + 4) / 160, 66 / 120]
        memory.add([{**proposal, 'handle_bbox': bbox}], (*packet[:1], depth, *packet[2:4], stamp, now[0]),
                   {**capture, 'x': (stamp - 10.) * .3}, name, expected_door_id=target)

    for stamp in (11., 12., 13.):
        now[0] = stamp
        observe(80, stamp, str(stamp))
    prior = memory.snapshot()[0]
    assert prior['handle']['multi_view_count'] == 3
    now[0] = 14.
    observe(86, 14., 'shifted')
    current = memory.snapshot()[0]
    assert current['handle']['position'] == prior['handle']['position']
    assert current['keyframe_id'] == prior['keyframe_id']
    assert resolve_handle_reference({'frame_id':'map', 'closed_doors':[current]}, target, 'map') is None
    assert not memory.reject_handle(target, stamp_s=13.5, reason='old_result')
    restored = ClosedDoorObservations(clock=lambda: now[0])
    restored.restore(memory.persist())
    assert restored.snapshot()[0].get('handle_conflict_stamp_s') is None
    now[0] = 15.
    observe(80, 15., 'reobserved')
    current = memory.snapshot()[0]
    assert current['keyframe_id'] == 'reobserved'
    assert resolve_handle_reference({'frame_id':'map', 'closed_doors':[current]}, target, 'map')


def test_fresh_handle_inspections_remain_usable_after_the_leaf_description_expires():
    from nara_handle_approach import resolve_handle_reference

    memory, packet, capture = fixture()
    target = memory.snapshot()[0]['id']
    now = [11.]
    memory.clock = lambda: now[0]
    depth = packet[1].copy()
    depth[48:66, 80:84] = 1.86
    proposal = {'bbox':[.2,.1,.8,.9], 'state':'unknown', 'kind':'unknown',
                'handle_bbox':[80/160,48/120,84/160,66/120],
                'handle_evaluation':'pull_handle', 'handle_only':True}

    def observe(stamp, x, *, detected=proposal):
        now[0] = stamp
        sample = (*packet[:1], depth, *packet[2:4], stamp, now[0])
        memory.add([detected], sample, {**capture, 'x':x}, f'view-{stamp}', expected_door_id=target)

    observe(12., 0.)
    observe(36., .3)
    observe(90., .6)
    observe(135., .9)
    door = memory.snapshot()[0]
    # Bounded chain-of-custody retains all 4 views: gaps are <=54s (<=120s),
    # latest view age is 0s (<=120s), and total span is 123s (<=240s), even
    # though the original leaf semantic description expired at 125s.
    assert door['handle']['multi_view_count'] == 4
    assert door['handle']['freshness_basis'] == 'chain_of_custody'
    assert door['handle']['oldest_view_age_s'] == 123.
    assert door['semantic_age_s'] == 125.
    assert resolve_handle_reference({'frame_id':'map', 'closed_doors':[door]}, target, 'map')
    assert door['handle']['visual_age_s'] == 0.

    observed_in_depth = {**proposal, 'handle_bbox':None, 'handle_evaluation':'uncertain'}
    observe(140., 1.2, detected=observed_in_depth)
    assert memory.snapshot()[0]['handle']['visual_age_s'] == 5.

    # Hard 240s span ceiling still expires the 12s view once now > 252s.
    observe(210., 1.5)
    now[0] = 253.
    aged = memory.snapshot()[0]
    assert all(v['metric_consistent'] is False for v in aged['handle_views'] if v['stamp_s'] == 12.)
    assert aged['handle']['oldest_view_age_s'] <= 240.

    restored = ClosedDoorObservations(clock=lambda: now[0])
    restored.restore(memory.persist())
    restored_door = restored.snapshot()[0]
    assert restored_door['handle']['visual_age_s'] is None
    assert resolve_handle_reference({'frame_id':'map', 'closed_doors':[restored_door]}, target, 'map') is None


def test_localized_saved_geometry_proposes_only_a_current_depth_corroborated_region():
    m,p,c=fixture();saved=m.persist();m.restore(saved);before=copy.deepcopy(m.entries)
    target=m.entries[0]['id']
    regions=m.region_candidates(p,c,expected_door_id=target,localized=True)
    assert len(regions)==1 and regions[0]['prior_observation_id']==target
    assert regions[0]['depth_agreement_fraction']>=.7
    assert regions[0]['proposal_origin']=='depth_corroborated_region_only'
    assert not any(k in regions[0] for k in ['handle_bbox','state','traversable','multi_view_count'])
    assert m.entries==before,'A crop proposal must not renew old semantics'
    assert m.region_candidates(p,c,expected_door_id=target,localized=False)==[]
    assert m.region_candidates(p,c,expected_door_id='unobserved',localized=True)==[]
    wrong=(*p[:1],np.full_like(p[1],4.),*p[2:])
    assert m.region_candidates(wrong,c,expected_door_id=target,localized=True)==[]
    assert m.region_candidates(p,{**c,'frame_id':'other'},expected_door_id=target,localized=True)==[]


def test_explicit_fresh_visual_answer_is_required_and_boxes_return_to_original_image():
    image=np.zeros((480,640,3),np.uint8)
    region={'bbox':[.2,.1,.8,.8],'prior_observation_id':'door-a','proposal_origin':'depth_corroborated_region_only'}
    answer={'candidate':'door','bbox':[.1,.2,.9,.8],'state':'unknown','kind':'unknown','description':'Esquadria visível.'}
    inspect=Mock(return_value={'answer':answer})
    proposals,evidence=inspect_door_region(image,region,inspect)
    x0,y0,x1,y1=evidence['crop_pixels']
    assert np.allclose(proposals[0]['bbox'],[(x0+.1*(x1-x0))/640,(y0+.2*(y1-y0))/480,
        (x0+.9*(x1-x0))/640,(y0+.8*(y1-y0))/480])
    assert proposals[0]['handle_bbox'] is None
    assert proposals[0]['proposal_origin']=='target_region_visual_confirmation'
    assert evidence['reply']['answer']==answer and inspect.call_count==1
    for candidate in ['other','uncertain']:
        negative={'answer':{'candidate':candidate,'bbox':None,'state':'unknown','kind':'unknown','description':'Não confirmado.'}}
        assert inspect_door_region(image,region,Mock(return_value=negative))[0]==[]
    assert inspect_door_region(image,region,Mock(side_effect=TimeoutError))[0]==[]


def test_region_schema_cannot_carry_actuation_or_invent_a_box_for_abstention():
    good={'candidate':'door','bbox':[.1,.1,.9,.9],'state':'closed','kind':'unknown','description':'Folha na esquadria.'}
    assert VisualDoorRegion.model_validate(good).candidate=='door'
    for bad in [{**good,'cmd_vel':1.},{**good,'bbox':None},{**good,'candidate':'other'},
                {**good,'bbox':[0.,float('nan'),1.,1.]}]:
        with pytest.raises(ValueError):VisualDoorRegion.model_validate(bad)


@pytest.mark.parametrize(('box', 'depth_support', 'calls'), [
    ([.42, .42, .48, .58], True, ['door_region']),
    ([.62, .42, .68, .58], True, ['door_region', 'door_handle']),
    ([.42, .42, .48, .58], False, ['door_region', 'door_handle']),
])
def test_focused_door_reuses_a_handle_only_when_current_depth_supports_it(box, depth_support, calls):
    import threading
    from unittest.mock import patch
    from nara_rgbd_mapping import MappingService

    _, packet, capture = fixture()
    if depth_support:
        packet[1][52:68, 70:75] = 1.85
    service = MappingService.__new__(MappingService)
    service.lock = threading.RLock()
    service._check_generation = Mock()
    region = {'bbox': [.0, .0, 1., 1.], 'prior_observation_id': 'portal-1',
              'proposal_origin': 'current_rgbd_jamb', 'capture_stamp_s': packet[4], 'frame_id': 'map'}
    state = {'packet': packet, 'capture': {**capture, 'jamb_target_region': region,
                                          'inspection_kind': 'requested_door'}, 'model': 'antigravity'}
    observed_tasks = []

    def inspect(encoded, *, task, context_image_base64=None):
        observed_tasks.append(task)
        if task == 'door_region':
            return {'answer': {'candidate': 'door', 'state': 'closed', 'bbox': [.2, .1, .8, .9],
                               'handle_bbox': box, 'description': 'Uma barra visível na folha.'}}
        return {'answer': {'candidate': 'uncertain', 'handle_bbox': None, 'description': 'Área incerta.'}}

    with patch.dict('os.environ', {'NARA_VLM_PROVIDER': 'antigravity'}), \
         patch('backend.agent.advisor_client.inspect_image', side_effect=inspect):
        service._extract_vlm(state)
    assert observed_tasks == calls
    proposal, = state['door_proposals']
    if len(calls) == 1:
        assert np.allclose(proposal['handle_bbox'], [70 / 160, 52 / 120, 75 / 160, 68 / 120])
        assert proposal['handle_evaluation'] == 'pull_handle'
    else:
        assert proposal['handle_bbox'] is None


def test_failed_focused_consultation_marks_perception_unavailable_and_backs_off():
    import threading
    from unittest.mock import patch
    from nara_rgbd_mapping import MappingService

    _, packet, capture = fixture()
    service = MappingService.__new__(MappingService)
    service.lock = threading.RLock()
    service._check_generation = Mock()
    service.vlm_retry_after = 0.
    service.status = {}
    region = {'bbox': [.2,.1,.8,.9], 'prior_observation_id': 'portal-1',
              'proposal_origin': 'current_rgbd_jamb', 'capture_stamp_s': packet[4], 'frame_id': 'map'}
    state = {'packet': packet, 'capture': {**capture, 'jamb_target_region': region,
                                          'inspection_kind': 'requested_door'}, 'model': 'antigravity'}
    with patch.dict('os.environ', {'NARA_VLM_PROVIDER': 'antigravity'}), \
         patch('backend.agent.advisor_client.inspect_image', side_effect=TimeoutError) as inspect:
        service._perception_extract(state)
        assert state['analysis_status'] == 'detector_only'
        assert state['door_proposals'] == []
        assert service.status['vlm']['state'] == 'unavailable'
        service._perception_extract(state.copy())
        inspect.assert_called_once()


def test_current_negative_revokes_handle_without_relocating_the_door_or_counting_a_view():
    m,p,c=fixture();p=list(p);p[1][52:68,70:75]=1.85
    m.add([{'bbox':[.2,.1,.8,.9],'state':'unknown','kind':'unknown','handle_bbox':[70/160,52/120,75/160,68/120]}],p,c,'positive')
    old=m.snapshot()[0];assert old['handle']
    assert m.reject_handle(old['id'],stamp_s=11.,reason='current_visual_region_not_a_door')
    current=m.snapshot()[0];assert current['handle'] is None and current['handle_views']==[]
    assert current['position']==old['position'] and current['semantic_age_s']==old['semantic_age_s']
    m.add([{'bbox':[.2,.1,.8,.9],'state':'unknown','kind':'unknown','handle_bbox':[70/160,52/120,75/160,68/120]}],p,c,'late')
    assert m.snapshot()[0]['handle'] is None


def test_mapping_asks_about_the_selected_region_when_full_scene_omits_the_door():
    import threading,base64,cv2
    from types import SimpleNamespace
    from unittest.mock import patch
    from nara_rgbd_mapping import MappingService
    m,p,c=fixture();target=m.snapshot()[0]['id'];service=MappingService.__new__(MappingService)
    service.lock=threading.RLock();service._check_generation=Mock();service.closed_doors=m
    service.slam_poses={};service.persistence_status={'localization':'slam_live'};service.fixed_frame='map'
    state={'generation':0,'packet':p,'model':'antigravity','capture':{**c,'inspection_kind':'requested_door_handle',
        'handle_mission':{'door_id':target}}}
    tasks=[]
    def inspect(encoded,*,task='scene',context_image_base64=None):
        tasks.append(task)
        if task=='scene':return {'provider':'test','model':'visual','answer':{'room_type':'desconhecido','description':'Divisória envidraçada com puxador.', 'objects':[],'doors':[]}}
        assert context_image_base64 is not None
        full=cv2.imdecode(np.frombuffer(base64.b64decode(context_image_base64),np.uint8),cv2.IMREAD_COLOR)
        assert full.shape==p[0].shape
        if task=='door_region':return {'answer':{'candidate':'door','bbox':[.1,.1,.9,.9],
            'state':'unknown','kind':'unknown','description':'Folha na esquadria.'}}
        return {'answer':{'candidate':'uncertain','handle_bbox':None,'description':'Puxador não confirmado.'}}
    with patch.dict('os.environ',{'NARA_VLM_PROVIDER':'antigravity'}),patch('backend.agent.advisor_client.inspect_image',side_effect=inspect):
        service._extract_vlm(state)
        assert tasks==['door_region','door_handle']
    assert len(state['door_proposals'])==1
    assert state['door_proposals'][0]['prior_observation_id']==target
    assert state['door_proposals'][0]['handle_bbox'] is None
    assert m.snapshot()[0]['handle'] is None
    assert state['output']['target_region_detail']['reply']['answer']['candidate']=='door'


def test_unlocalized_map_uses_discovery_and_fresh_open_region_revokes_handle():
    import threading
    from unittest.mock import patch
    from nara_rgbd_mapping import MappingService
    m,p,c=fixture();target=m.snapshot()[0]['id'];service=MappingService.__new__(MappingService)
    service.lock=threading.RLock();service._check_generation=Mock();service.closed_doors=m
    service.slam_poses={};service.persistence_status={'localization':'awaiting_slam_relocalization'};service.fixed_frame='map'
    state={'generation':0,'packet':p,'model':'antigravity','capture':{**c,'inspection_kind':'requested_door_handle',
        'handle_mission':{'door_id':target}}}
    scene={'provider':'test','model':'visual','answer':{'room_type':'desconhecido','description':'Incerto.','objects':[],'doors':[]}}
    with patch.dict('os.environ',{'NARA_VLM_PROVIDER':'antigravity'}),patch('backend.agent.advisor_client.inspect_image',return_value=scene) as inspect:
        service._extract_vlm(state)
        assert inspect.call_count==1
        assert inspect.call_args.kwargs.get('task','scene')=='scene'
    service.persistence_status={'localization':'slam_live'}
    current={'answer':{'candidate':'door','bbox':[.2,.1,.8,.9],'state':'open','kind':'unknown',
                       'description':'Folha deslocada, abertura visível.'}}
    state={**state,'model':'antigravity'}
    with patch.dict('os.environ',{'NARA_VLM_PROVIDER':'antigravity'}),patch('backend.agent.advisor_client.inspect_image',return_value=current) as inspect:
        service._extract_vlm(state)
        assert inspect.call_count==1,'An open region must not trigger a handle inspection'
        assert inspect.call_args.kwargs['task']=='door_region'
        assert state['door_proposals'][0]['state']=='open'
        assert state['handle_rejection']=={'door_id':target,'stamp_s':p[4],'reason':'current_visual_region_open'}


def test_real_current_visual_confirmation_needs_perspective_region_to_exclude_coplanar_wall():
    import json
    from nara_closed_doors import surface_support,handle_support
    folder=Path(__file__).parent/'fixtures'
    raw=np.load(folder/'target_region_depth.npz',allow_pickle=False)
    meta=json.loads((folder/'target_region_depth.json').read_text())
    proposal=meta['proposal'];depth,k,transform=[raw[key] for key in ['depth','k','transform']]
    assert surface_support(depth,k,transform,proposal['bbox']) is None,'Original wide rectangle includes unrelated coplanar wall'
    assert handle_support(depth,k,transform,proposal['handle_bbox']) is not None,'The current protrusion itself has metric support'
    m=ClosedDoorObservations(clock=lambda:11.);m.restore(meta['prior']);poses={int(key):value for key,value in meta['poses'].items()}
    packet=(np.zeros((*depth.shape,3),np.uint8),depth,k,transform,255.,10.)
    target=meta['capture']['handle_mission']['door_id']
    m.add([proposal],packet,meta['capture'],'fresh-visual-confirmation-replay',poses,expected_door_id=target)
    current=m.snapshot(poses)[0]
    assert current['keyframe_id']=='fresh-visual-confirmation-replay'
    assert current['handle']['multi_view_count']==1,'One reprocessed sensor image cannot count as several views'
    assert .45<=current['surface_width_m']<=3. and current['surface_height_m']>=.7
    assert current['traversable'] is False and current['depth_is_door_surface'] is False


def test_invalid_perspective_mask_cannot_supply_surface_support():
    from nara_closed_doors import surface_support
    m,p,c=fixture();box=[.2,.1,.8,.9]
    for polygon in [[],[[.2,.2],[.8,.8]],[[float('nan'),0.]]*4,
                    [[.1,.1],[.9,.9],[.1,.9],[.9,.1]],[[20.,20.],[21.,20.],[21.,21.],[20.,21.]]]:
        assert surface_support(p[1],p[2],p[3],box,support_polygon=polygon) is None
    assert surface_support(p[1],p[2],p[3],box,support_polygon=[[.2,.1],[.8,.1],[.8,.9],[.2,.9]])


def test_malformed_negative_answer_is_not_promoted_to_a_valid_contradiction():
    image=np.zeros((120,160,3),np.uint8)
    region={'bbox':[.2,.1,.8,.9],'prior_observation_id':'door-a','proposal_origin':'depth_corroborated_region_only'}
    invalid={'answer':{'candidate':'other','bbox':[.1,.1,.9,.9],'state':'closed','kind':'glass_sliding','description':'Resposta contraditória.'}}
    proposals,evidence=inspect_door_region(image,region,Mock(return_value=invalid))
    assert not proposals and 'classification' not in evidence
    assert evidence['error']=='ValidationError'


def test_focused_door_retains_perspective_support_without_full_scene_query():
    import threading
    from unittest.mock import patch
    from nara_rgbd_mapping import MappingService
    m,p,c=fixture();target=m.snapshot()[0]['id'];service=MappingService.__new__(MappingService)
    service.lock=threading.RLock();service._check_generation=Mock();service.closed_doors=m
    service.slam_poses={};service.persistence_status={'localization':'slam_live'};service.fixed_frame='map'
    state={'generation':0,'packet':p,'model':'antigravity','capture':{**c,'inspection_kind':'requested_door_handle','handle_mission':{'door_id':target}}}
    tasks=[]
    def inspect(image,*,task='scene',context_image_base64=None):
        tasks.append(task)
        if task=='door_region':return {'answer':{'candidate':'door','description':'Esquadria.',
            'bbox':[.15,.1,.85,.9],'state':'unknown','kind':'unknown'}}
        return {'answer':{'candidate':'uncertain','handle_bbox':None,'description':'Incerto.'}}
    with patch.dict('os.environ',{'NARA_VLM_PROVIDER':'antigravity'}),patch('backend.agent.advisor_client.inspect_image',side_effect=inspect):
        service._extract_vlm(state)
    assert tasks==['door_region','door_handle'],'A selected region needs no full-room inventory'
    assert state['door_proposals'][0]['support_polygon']
    x0,y0,x1,y1=state['output']['target_region_detail']['crop_pixels']
    assert np.allclose(state['door_proposals'][0]['bbox'],
        [(x0+.15*(x1-x0))/160,(y0+.1*(y1-y0))/120,
         (x0+.85*(x1-x0))/160,(y0+.9*(y1-y0))/120])
    assert state['door_proposals'][0]['prior_observation_id']==target


def test_requested_reobservation_carries_an_explicit_observed_target_without_inventing_a_mission():
    from test_handle_observation_mission import fixture as service_fixture
    from unittest.mock import patch
    service,packet,capture=service_fixture()
    with patch.dict('os.environ',{'NARA_AI_ENABLED':'1'}):
        assert service.request_event('requested_door_handle','explicit-request',target_id='door-a')
        event=service.events.take();assert event['payload'][1]['handle_target_id']=='door-a'
        assert 'handle_mission' not in event['payload'][1]
        assert not service.request_event('requested_door_handle','unobserved',target_id='unknown')
        assert not service.request_event('room_entry','wrong-task',target_id='door-a')


def test_local_handle_request_classifies_measured_component_and_survives_new_geometry():
    import json
    import threading
    from unittest.mock import patch
    from nara_door_vision import DoorVisionDetector
    from nara_rgbd_mapping import MappingService

    path = Path(__file__).parent / 'fixtures/frontal_glass_door_far_rgbd.npz'
    with np.load(path) as data:
        packet = (*(data[key] for key in ('rgb','depth','k','transform')), 10., 10.)
    capture = {'x':0.,'y':0.,'yaw':0.,'frame_id':'map'}
    service = MappingService.__new__(MappingService)
    service.lock = threading.RLock()
    service._check_generation = Mock()
    service.closed_doors = ClosedDoorObservations(clock=lambda:11.)
    service.slam_poses = {}
    service.persistence_status = {'localization':'slam_live'}
    with patch.dict('os.environ', {'NARA_DOOR_PROFILE':'edges','NARA_DOOR_YOLO_WEIGHTS':''}):
        detector = DoorVisionDetector()
        detector.detect(*packet[:4])
    service.closed_doors.add(detector.blocked_frames, packet, capture, None, geometry_only=True)
    door, = service.closed_doors.snapshot()
    target = door['id']
    state = {'packet':packet, 'model':'qwen3.5:2b',
        'capture':{**capture,'inspection_kind':'requested_door_handle','handle_target_id':target}}
    response = Mock()
    response.json.return_value = {'message':{'content':json.dumps({
        'candidate':'pull_handle','handle_bbox':[455,230,530,690],
        'description':'Uma barra vertical fixa junto à folha.'})}}
    with patch.dict('os.environ', {'NARA_VLM_PROVIDER':'ollama'}), \
         patch('requests.post',return_value=response) as query:
        service._extract_vlm(state)
    query.assert_called_once()
    detail, = state['output']['door_details']
    assert detail['accepted_handle_bbox'] == detail['geometric_candidate']['bbox']
    assert state['proposals'] == []
    assert state['door_proposals'][0]['prior_observation_id'] == target

    newer = (*packet[:4], 10.5, 10.5)
    service.closed_doors.add(detector.blocked_frames, newer, capture, None, geometry_only=True)
    service.closed_doors.add(state['door_proposals'], packet, capture, 'handle-view', expected_door_id=target)
    current, = service.closed_doors.snapshot()
    assert current['id'] == target and current['keyframe_id'] == 'handle-view'
    assert current['source'] == 'rgbd_blocking_surface'
    assert current['handle']['multi_view_count'] == 1
    assert current['traversable'] is False
    semantic_age = current['semantic_age_s']

    # The model marks a different box. Preserve the first visual identity
    # only if the next depth frame measures a consistent component.
    shifted = packet[3].copy()
    shifted[1,3] += .025
    next_packet = (*packet[:3], shifted, 11., 11.)
    next_state = {**state,'packet':next_packet,
                  'capture':{**state['capture'],'x':.20}}
    response.json.return_value = {'message':{'content':json.dumps({
        'candidate':'pull_handle','handle_bbox':[1,1,120,120],
        'description':'Caixa visual em outra região.'})}}
    with (patch.dict('os.environ', {'NARA_VLM_PROVIDER':'ollama'}),
          patch('requests.post', return_value=response)):
        service._extract_vlm(next_state)
    assert next_state['output']['door_details'][0]['rejected']=='visual_box_does_not_match_measured_component'
    unsupported = (*next_packet[:1], np.full_like(next_packet[1], 6.), *next_packet[2:])
    service.closed_doors.add(next_state['door_proposals'], unsupported, next_state['capture'],
                            'unsupported', expected_door_id=target)
    assert service.closed_doors.snapshot()[0]['keyframe_id']=='handle-view'
    service.closed_doors.add(next_state['door_proposals'], next_packet, next_state['capture'],
                            'second-view', expected_door_id=target)
    current, = service.closed_doors.snapshot()
    assert current['handle']['multi_view_count']==2
    assert current['handle']['verification']=='prior_visual_hypothesis_with_current_rgbd_tracking'
    assert current['semantic_age_s']==semantic_age
    service.closed_doors.reject_handle(target,stamp_s=12.,reason='current_visual_component_not_a_handle')
    service.closed_doors.add(next_state['door_proposals'], (*next_packet[:4],13.,11.),
                            next_state['capture'],'contradicted',expected_door_id=target)
    assert service.closed_doors.snapshot()[0]['handle'] is None


def test_slow_semantics_can_be_shown_only_with_new_depth_without_renewing_authority():
    import threading
    from types import SimpleNamespace
    from backend.agent.context import current_door_observations
    m,p,c=fixture();now=[30.]
    m.clock=lambda:now[0]
    assert m.projected_preview(p,c,localized=True)==[],'Old depth is not current visibility'
    p=(*p[:4],30.,30.)
    before=copy.deepcopy(m.entries)
    projected=m.projected_preview(p,c,localized=True)
    assert len(projected)==1 and projected[0]['current_depth_verified']
    assert m.entries==before,'Display reprojection cannot refresh semantics or handle views'
    assert m.projected_preview(p,c,localized=False)==[]
    wrong=(*p[:1],np.full_like(p[1],4.),*p[2:])
    assert m.projected_preview(wrong,c,localized=True)==[]
    frame={'received_at':30.,'capture_pose':[c['x'],c['y'],c['yaw']],
           'doors':[],'door_candidates':projected}
    mapping=SimpleNamespace(lock=threading.RLock(),memory=SimpleNamespace(lock=threading.RLock(),latest_pose=[c['x'],c['y'],c['yaw']]),detection_preview=frame)
    snapshot={'sensor_age_s':.1,'frame_id':c['frame_id'],'semantic_memory':{'last_visit_pose':[c['x'],c['y'],c['yaw']]},'closed_doors':m.snapshot()}
    with __import__('unittest.mock',fromlist=['patch']).patch('backend.agent.context.time.monotonic',return_value=30.):
        observed=current_door_observations(mapping,snapshot)
    assert len(observed)==1 and observed[0]['id']==projected[0]['id']
    assert observed[0]['distance_m'] is None and not observed[0]['traversable']
    now[0]=140.
    p=(*p[:4],140.,140.)
    assert m.projected_preview(p,c,localized=True)==[],'Semantic expiry remains enforced even with new depth'


def _frontal_door_scene(*, blocked_leaf=False, oblique=False):
    """Build a realistic calibrated RGB-D packet with real wall jambs and interior depth."""
    import time
    h, w = 240, 320
    rgb = np.full((h, w, 3), 128, dtype=np.uint8)
    k = np.array([[160., 0., 160.], [0., 160., 120.], [0., 0., 1.]])
    tf = np.array([[0., 0., 1., 0.], [-1., 0., 0., 0.], [0., -1., 0., 1.2], [0., 0., 0., 1.]])
    now_t = time.monotonic()
    if oblique:
        # Doorway 4.8 m away at ~67 deg grazing incidence on right corridor wall (y = -2.0).
        # Raycast exact pinhole depth for the corridor wall y = -2.0 with open doorway x in (4.1, 5.5).
        v, u = np.mgrid[0:h, 0:w]
        depth = np.full((h, w), 8.0, dtype=np.float32)
        right_half = u > 165
        wall_z = np.where(right_half, 2.0 * 160.0 / np.maximum(u - 160.0, 1.0), 8.0)
        depth[right_half] = np.clip(wall_z[right_half], 0.5, 10.0)
        z_on_wall = 1.2 - (v - 120.0) * wall_z / 160.0
        open_slit = right_half & (wall_z > 4.08) & (wall_z < 5.52) & (z_on_wall >= 0.0) & (z_on_wall <= 2.18)
        depth[open_slit] = 7.5
        portal = {
            'id': 'portal-oblique', 'x': 4.8, 'y': -2.0, 'yaw': -np.pi / 2,
            'width_m': 1.6, 'frame_id': 'map', 'tracking_status': 'confirmed',
            'bbox': [0.67, 0.35, 0.76, 0.72],
            'frame_outline_3d': [[4.0, -2.0, 0.], [4.0, -2.0, 2.2], [5.6, -2.0, 2.2], [5.6, -2.0, 0.]],
        }
        packet = (rgb, depth, k, tf, 20., now_t)
        capture = {'x': 0., 'y': 0., 'yaw': 0., 'frame_id': 'map', 'map_id': 'map-a', 'stamp_s': 20.}
        region = {
            'bbox': [0.67, 0.35, 0.76, 0.72], 'prior_observation_id': 'portal-oblique',
            'resolved_target_id': 'portal-oblique', 'proposal_origin': 'current_rgbd_jamb',
            'capture_stamp_s': 20., 'frame_id': 'map',
            'x': 4.8, 'y': -2.0, 'yaw': -np.pi / 2, 'width_m': 1.6,
            'frame_outline_3d': portal['frame_outline_3d'],
        }
        return packet, capture, portal, region

    # Frontal doorway at x=2.0 m, y in [-0.8, +0.8] (1.6 m clear opening), z in [0, 2.2].
    # Flanking walls at x=2.0 m outside |y| >= 0.78 m give real jamb depth corroboration!
    v, u = np.mgrid[0:h, 0:w]
    y_at_2m = -(u - 160.) * 2.0 / 160.
    z_at_2m = 1.2 - (v - 120.) * 2.0 / 160.
    depth = np.full((h, w), 2.0, dtype=np.float32)
    inside_opening = (np.abs(y_at_2m) < 0.76) & (z_at_2m >= 0.0) & (z_at_2m <= 2.15)
    if not blocked_leaf:
        # Unobstructed room interior 5.0 m behind the doorway plane.
        depth[inside_opening] = 5.0
    portal = {
        'id': 'portal-1', 'x': 2.0, 'y': 0.0, 'yaw': 0.0,
        'width_m': 1.6, 'frame_id': 'map', 'tracking_status': 'confirmed',
        'bbox': [0.30, 0.16, 0.70, 0.99],
        'frame_outline_3d': [[2.0, 0.8, 0.0], [2.0, 0.8, 2.2], [2.0, -0.8, 2.2], [2.0, -0.8, 0.0]],
    }
    packet = (rgb, depth, k, tf, 20., now_t)
    capture = {'x': 0., 'y': 0., 'yaw': 0., 'frame_id': 'map', 'map_id': 'map-a', 'stamp_s': 20.}
    region = {
        'bbox': [0.30, 0.16, 0.70, 0.99], 'prior_observation_id': 'portal-1',
        'resolved_target_id': 'portal-1', 'proposal_origin': 'current_rgbd_jamb',
        'capture_stamp_s': 20., 'frame_id': 'map',
        'x': 2.0, 'y': 0.0, 'yaw': 0.0, 'width_m': 1.6,
        'frame_outline_3d': portal['frame_outline_3d'],
    }
    return packet, capture, portal, region


def test_local_ollama_executes_focused_door_crop_instead_of_full_scene_inventory():
    import json
    import threading
    from unittest.mock import patch
    from nara_rgbd_mapping import MappingService

    packet, capture, _, region = _frontal_door_scene(blocked_leaf=False)
    service = MappingService.__new__(MappingService)
    service.lock = threading.RLock()
    service._check_generation = Mock()
    service.closed_doors = ClosedDoorObservations()
    service.slam_poses = {}
    service.persistence_status = {'localization': 'current_session'}
    state = {
        'packet': packet,
        'capture': {**capture, 'inspection_kind': 'requested_door', 'jamb_target_region': region},
        'model': 'qwen3.5:2b',
    }
    reply = Mock()
    reply.json.return_value = {
        'done': True,
        'message': {
            'content': json.dumps({
                'candidate': 'door',
                'bbox': [120, 80, 880, 920],
                'handle_bbox': None,
                'state': 'open',
                'kind': 'unknown',
                'passage_class': 'open_passage',
                'floor_continues_unbroken': True,
                'glass_cues_visible': False,
                'interior_clearly_visible': True,
                'description': 'Vão frontal completamente livre com piso contínuo e interior visível.',
            })
        },
    }
    with patch.dict('os.environ', {'NARA_VLM_PROVIDER': 'ollama'}), \
         patch('requests.post', return_value=reply) as post:
        service._extract_vlm(state)

    post.assert_called_once()
    sent = post.call_args.kwargs['json']
    assert sent['model'] == 'qwen3.5:2b'
    assert sent['think'] is False
    # Unconstrained observe-then-JSON avoids 2B grammar-lock glass blindness
    # while requiring explicit passage_class/closed_glass/open_passage JSON output.
    prompt_text = sent['messages'][0]['content']
    assert 'passage_class' in prompt_text
    assert 'closed_glass' in prompt_text
    assert 'open_passage' in prompt_text
    assert state['output']['inspection_scope'] == 'door_detail'
    assert state['output']['provider'] == 'ollama'
    assert state['output']['target_region_detail']['classification']['state'] == 'open'
    assert state['proposals'] == []
    assert state['model'] == 'ollama:qwen3.5:2b'


def test_frontal_rgbd_and_vlm_open_confirms_opening_evidence_and_invalidates_on_blocking_or_reset():
    import threading
    import time
    from collections import deque
    from types import SimpleNamespace
    from nara_detection_preview import door_camera_view
    from nara_rgbd_mapping import MappingService

    packet, capture, portal, region = _frontal_door_scene(blocked_leaf=False)
    service = MappingService.__new__(MappingService)
    service.lock = threading.RLock()
    service.suspended = False
    service.generation = 4
    service.fixed_frame = 'map'
    service.store = SimpleNamespace(manifest={'map_id': 'map-a'})
    service.persistence_status = {'localization': 'current_session'}
    service.slam_poses = {}
    service.status = {}
    service.closed_doors = ClosedDoorObservations(clock=time.monotonic)
    service.map = object()
    service.memory = SimpleNamespace(lock=threading.RLock(), portals=[copy.deepcopy(portal)], latest_pose=[0., 0., 0.])
    service.save = Mock()
    service.packet = packet
    done_ev = threading.Event()
    service.door_inspections = {
        'insp-1': {
            'id': 'insp-1', 'target_id': 'portal-1', 'resolved_target_id': 'portal-1',
            'status': 'running', 'created_at': time.monotonic(), 'generation': 4, 'done_event': done_ev,
        }
    }
    frame_preview = {
        'received_at': packet[-1], 'capture_pose': [0., 0., 0.],
        'doors': [copy.deepcopy(portal)], 'door_candidates': [],
    }
    service.detection_preview = frame_preview
    service.detection_frames = deque([frame_preview], maxlen=12)

    state = {
        'generation': 4,
        'packet': packet,
        'model': 'ollama:qwen3.5:2b',
        'capture': {**capture, 'inspection_kind': 'requested_door', 'jamb_target_region': region, 'door_inspection_id': 'insp-1'},
        'target_map': service.map,
        'memory': service.memory,
        'observations': SimpleNamespace(description='Passagem aberta e livre.'),
        'image_b64': '',
        'proposals': [],
        'door_proposals': [{'bbox': region['bbox'], 'state': 'open', 'kind': 'unknown'}],
        'objects': [],
        'frame': {'id': 'view-open-1'},
        'started': time.monotonic(),
        'output': {
            'provider': 'ollama',
            'inspection_scope': 'door_detail',
            'target_region_detail': {
                'classification': {
                    'candidate': 'door', 'bbox': [.1, .1, .9, .9], 'state': 'open', 'kind': 'unknown',
                    'passage_class': 'open_passage', 'floor_continues_unbroken': True,
                    'glass_cues_visible': False, 'interior_clearly_visible': True,
                    'description': 'Passagem aberta e livre.',
                },
            },
        },
    }
    service._perception_finish(state)

    assert done_ev.is_set()
    ev = service.get_opening_evidence('portal-1')
    assert ev is not None
    assert ev['source'] == 'frontal_rgbd_vlm'
    assert ev['leaf_state'] == 'open'
    assert ev['status'] == 'open_confirmed'
    assert ev['stamp_s'] == 20.0
    assert ev['pose'] == {'x': 0.0, 'y': 0.0, 'yaw': 0.0}
    assert ev['camera_range_m'] == pytest.approx(2.0, abs=0.05)
    assert ev['incidence_deg'] <= 5.0
    assert ev['clear_ratio'] >= 0.55
    assert service.memory.portals[0]['opening_evidence']['leaf_state'] == 'open'
    assert service.frontal_door_verdicts['portal-1']['open_visual_confirmed'] is True

    # Detection preview accurately exposes open_confirmed without guessing!
    with service.lock:
        view = door_camera_view(service, time.monotonic())
    assert view['doors'][0]['opening_status'] == 'open_confirmed'
    assert view['doors'][0]['door_status'] == 'open_confirmed'

    # Blocking surface appears -> opening_evidence is strictly invalidated immediately!
    blocked_pkt, blocked_cap, blocked_portal, _ = _frontal_door_scene(blocked_leaf=True)
    service.packet = blocked_pkt
    service._invalidate_opening_evidence_for_blocking(
        [{**blocked_portal, 'blocking_surface_measured': True}], [], blocked_pkt, blocked_cap, memory=service.memory,
    )
    revoked = service.get_opening_evidence('portal-1')
    assert revoked['status'] == 'closed_or_glass'
    assert revoked['blocking_surface_measured'] is True
    assert 'opening_evidence' not in service.memory.portals[0]
    with service.lock:
        view_blocked = door_camera_view(service, time.monotonic())
    assert view_blocked['doors'][0]['opening_status'] == 'closed_or_glass'

    # Map / generation change invalidates opening_evidence strictly!
    service.generation = 5
    assert service.get_opening_evidence('portal-1') is None


def test_transparent_glass_door_with_clear_depth_stays_fail_closed_glass_hypothesis():
    import threading
    import time
    from collections import deque
    from types import SimpleNamespace
    from nara_detection_preview import door_camera_view
    from nara_rgbd_mapping import MappingService

    # Stereo depth sees straight through clean transparent glass (rgbd_aperture_clear=True)!
    packet, capture, portal, region = _frontal_door_scene(blocked_leaf=False)
    service = MappingService.__new__(MappingService)
    service.lock = threading.RLock()
    service.suspended = False
    service.generation = 1
    service.fixed_frame = 'map'
    service.store = SimpleNamespace(manifest={'map_id': 'map-a'})
    service.persistence_status = {'localization': 'current_session'}
    service.slam_poses = {}
    service.status = {}
    service.closed_doors = ClosedDoorObservations(clock=time.monotonic)
    service.map = object()
    service.memory = SimpleNamespace(lock=threading.RLock(), portals=[copy.deepcopy(portal)], latest_pose=[0., 0., 0.])
    service.save = Mock()
    service.packet = packet
    frame_preview = {'received_at': packet[-1], 'capture_pose': [0., 0., 0.], 'doors': [copy.deepcopy(portal)], 'door_candidates': []}
    service.detection_preview = frame_preview
    service.detection_frames = deque([frame_preview], maxlen=12)

    state = {
        'generation': 1, 'packet': packet, 'model': 'ollama:qwen3.5:2b',
        'capture': {**capture, 'inspection_kind': 'requested_door', 'jamb_target_region': region},
        'target_map': service.map, 'memory': service.memory,
        'observations': SimpleNamespace(description='Porta de vidro fechada com faixa fosca e reflexo.'),
        'image_b64': '', 'proposals': [], 'door_proposals': [], 'objects': [],
        'frame': {'id': 'view-glass-1'}, 'started': time.monotonic(),
        'output': {
            'provider': 'ollama', 'inspection_scope': 'door_detail',
            'target_region_detail': {
                'classification': {
                    'candidate': 'door', 'bbox': [.1, .1, .9, .9], 'state': 'closed', 'kind': 'glass_sliding',
                    'passage_class': 'closed_glass', 'floor_continues_unbroken': False,
                    'glass_cues_visible': True, 'interior_clearly_visible': True,
                    'description': 'Porta de vidro fechada com faixa fosca e reflexo.',
                },
            },
        },
    }
    service._perception_finish(state)

    verdict = service.get_opening_evidence('portal-1')
    assert verdict['status'] == 'closed_or_glass'
    assert verdict['hypothesis'] == 'glass_hypothesis'
    assert verdict['glass_hypothesis'] is True
    assert verdict['open_visual_confirmed'] is False
    assert service.memory.portals[0]['glass_hypothesis'] is True
    # Persisted fail-closed onto closed_doors even without a depth plane on transparent glass!
    closed_snap = service.closed_doors.snapshot()
    assert len(closed_snap) == 1
    assert closed_snap[0]['state'] == 'glass_hypothesis'
    assert closed_snap[0]['traversable'] is False
    assert closed_snap[0]['observed_portal_id'] == 'portal-1'
    with service.lock:
        view = door_camera_view(service, time.monotonic())
    assert view['doors'][0]['opening_status'] == 'closed_or_glass'
    assert view['doors'][0]['glass_detected'] is True


def test_solid_blocking_surface_vetoes_vlm_open_hallucination():
    import threading
    import time
    from types import SimpleNamespace
    from nara_rgbd_mapping import MappingService

    # Solid closed door blocks RGB-D slab at x=2.0 m, yet VLM erroneously claims state='open'!
    packet, capture, portal, region = _frontal_door_scene(blocked_leaf=True)
    service = MappingService.__new__(MappingService)
    service.lock = threading.RLock()
    service.suspended = False
    service.generation = 1
    service.fixed_frame = 'map'
    service.store = SimpleNamespace(manifest={'map_id': 'map-a'})
    service.persistence_status = {'localization': 'current_session'}
    service.slam_poses = {}
    service.status = {}
    service.closed_doors = ClosedDoorObservations(clock=time.monotonic)
    service.map = object()
    service.memory = SimpleNamespace(lock=threading.RLock(), portals=[copy.deepcopy(portal)], latest_pose=[0., 0., 0.])
    service.save = Mock()

    state = {
        'generation': 1, 'packet': packet, 'model': 'ollama:qwen3.5:2b',
        'capture': {**capture, 'inspection_kind': 'requested_door', 'jamb_target_region': region},
        'target_map': service.map, 'memory': service.memory,
        'observations': SimpleNamespace(description='Passagem aberta.'),
        'image_b64': '', 'proposals': [], 'door_proposals': [], 'objects': [],
        'frame': {'id': 'view-solid-veto'}, 'started': time.monotonic(),
        'output': {
            'provider': 'ollama', 'inspection_scope': 'door_detail',
            'target_region_detail': {
                'classification': {
                    'candidate': 'door', 'bbox': [.1, .1, .9, .9], 'state': 'open', 'kind': 'unknown',
                    'passage_class': 'open_passage', 'floor_continues_unbroken': True,
                    'glass_cues_visible': False, 'interior_clearly_visible': True,
                    'description': 'Passagem aberta.',
                },
            },
        },
    }
    service._perception_finish(state)

    verdict = service.get_opening_evidence('portal-1')
    assert verdict['status'] == 'closed_or_glass'
    assert verdict['hypothesis'] == 'closed_hypothesis'
    assert verdict['blocking_surface_measured'] is True
    assert verdict['open_visual_confirmed'] is False
    assert service.memory.portals[0]['closed_hypothesis'] is True
    assert len(service.closed_doors.snapshot()) == 1
    assert service.closed_doors.snapshot()[0]['traversable'] is False


def test_oblique_far_door_cannot_confirm_open_and_exposes_needs_approach():
    import threading
    import time
    from collections import deque
    from types import SimpleNamespace
    from nara_detection_preview import door_camera_view
    from nara_rgbd_mapping import MappingService

    packet, capture, portal, region = _frontal_door_scene(oblique=True)
    service = MappingService.__new__(MappingService)
    service.lock = threading.RLock()
    service.suspended = False
    service.generation = 1
    service.fixed_frame = 'map'
    service.store = SimpleNamespace(manifest={'map_id': 'map-a'})
    service.persistence_status = {'localization': 'current_session'}
    service.slam_poses = {}
    service.status = {}
    service.closed_doors = ClosedDoorObservations(clock=time.monotonic)
    service.map = object()
    service.memory = SimpleNamespace(lock=threading.RLock(), portals=[copy.deepcopy(portal)], latest_pose=[0., 0., 0.])
    service.save = Mock()
    service.packet = packet
    frame_preview = {'received_at': packet[-1], 'capture_pose': [0., 0., 0.], 'doors': [copy.deepcopy(portal)], 'door_candidates': []}
    service.detection_preview = frame_preview
    service.detection_frames = deque([frame_preview], maxlen=12)

    state = {
        'generation': 1, 'packet': packet, 'model': 'ollama:qwen3.5:2b',
        'capture': {**capture, 'inspection_kind': 'requested_door', 'jamb_target_region': region},
        'target_map': service.map, 'memory': service.memory,
        'observations': SimpleNamespace(description='Parece aberta ao fundo.'),
        'image_b64': '', 'proposals': [], 'door_proposals': [], 'objects': [],
        'frame': {'id': 'view-oblique'}, 'started': time.monotonic(),
        'output': {
            'provider': 'ollama', 'inspection_scope': 'door_detail',
            'target_region_detail': {
                'classification': {
                    'candidate': 'door', 'bbox': [.1, .1, .9, .9], 'state': 'open', 'kind': 'unknown',
                    'description': 'Parece aberta ao fundo.',
                },
            },
        },
    }
    service._perception_finish(state)

    verdict = service.get_opening_evidence('portal-oblique')
    assert verdict['status'] == 'needs_approach'
    assert verdict['leaf_state'] == 'unknown'
    assert verdict['open_visual_confirmed'] is False
    assert verdict['camera_range_m'] > 4.0
    assert verdict['incidence_deg'] > 50.0
    with service.lock:
        view = door_camera_view(service, time.monotonic())
    assert view['doors'][0]['opening_status'] == 'needs_approach'


def test_detection_preview_opening_status_transitions_all_four_states_and_annotates():
    import time
    from nara_detection_preview import annotate, classify_door_opening_status

    packet, _, portal, _ = _frontal_door_scene(blocked_leaf=False)
    now_t = packet[-1]
    unconfirmed_jamb = {'id': 'jamb-1', 'x': 2.0, 'y': 0.0, 'yaw': 0.0, 'frame_geometry_status': 'jamb_depth_measured'}

    # 1. Unconfirmed jamb -> needs_approach
    assert classify_door_opening_status(unconfirmed_jamb, packet=packet, now=now_t) == 'needs_approach'
    # 2. Active inspection -> verifying
    assert classify_door_opening_status(unconfirmed_jamb, packet=packet, now=now_t, inspecting_ids={'jamb-1'}) == 'verifying'
    assert classify_door_opening_status(portal, packet=packet, now=now_t) == 'verifying'
    # 3. Verified frontal real-sensor evidence -> open_confirmed
    open_ev = {
        'source': 'frontal_rgbd_vlm', 'leaf_state': 'open', 'status': 'open_confirmed',
        'blocking_surface_measured': False, 'recorded_monotonic': now_t,
    }
    assert classify_door_opening_status(portal, packet=packet, now=now_t, opening_evidence=open_ev) == 'open_confirmed'
    # Expired evidence cannot remain open_confirmed!
    assert classify_door_opening_status(portal, packet=packet, now=now_t + 30.0, opening_evidence=open_ev) == 'verifying'
    # 4. Blocking surface or glass hypothesis always wins -> closed_or_glass
    assert classify_door_opening_status(
        {**portal, 'blocking_surface_measured': True}, packet=packet, now=now_t, opening_evidence=open_ev,
    ) == 'closed_or_glass'
    assert classify_door_opening_status(
        portal, packet=packet, now=now_t, opening_evidence={**open_ev, 'glass_hypothesis': True},
    ) == 'closed_or_glass'

    # annotate() cleanly renders all four statuses without mutating input RGB.
    rgb = np.zeros((120, 160, 3), dtype=np.uint8)
    for st in ('open_confirmed', 'verifying', 'closed_or_glass', 'needs_approach'):
        jpeg = annotate(rgb, [{**portal, 'opening_status': st}], [], 20.0)
        assert jpeg is not None and jpeg.startswith(b'\xff\xd8')
    assert not rgb.any()


def test_repeated_request_event_requested_door_bypasses_permanent_seen_and_uses_portal_fallback():
    import time
    from types import SimpleNamespace
    from unittest.mock import patch
    from test_handle_observation_mission import fixture as service_fixture

    service, packet, capture = service_fixture()
    now_t = time.monotonic()
    outline = [[2., .8, 0.], [2., .8, 2.4], [2., -.8, 2.4], [2., -.8, 0.]]
    portal = {
        'id': 'portal-1', 'frame_id': 'test/map', 'tracking_status': 'confirmed',
        'x': 2., 'y': 0., 'yaw': 0., 'width_m': 1.6, 'frame_outline_3d': outline,
    }
    service.detection_frames = [{'received_at': now_t, 'doors': [portal]}]
    service.memory = SimpleNamespace(portals=[portal])
    service.persistence_status = {'localization': 'current_session'}

    with patch.dict('os.environ', {'NARA_AI_ENABLED': '1'}):
        assert service.request_event('requested_door', 'selected-jamb-needs-current-aperture:portal-1', target_id='portal-1')
        assert service.events.take() is not None
        # Repeat with the EXACT same static key must succeed (no permanent seen blacklist!).
        assert service.request_event('requested_door', 'selected-jamb-needs-current-aperture:portal-1', target_id='portal-1')
        assert service.events.take() is not None
        # Even after detection_frames evicts the door, confirmed memory.portals fallback still builds the ROI!
        service.detection_frames = []
        assert service.request_event('requested_door', 'selected-jamb-needs-current-aperture:portal-1', target_id='portal-1')
        ev = service.events.take()
        assert ev is not None
        assert ev['payload'][1]['jamb_target_region']['resolved_target_id'] == 'portal-1'
