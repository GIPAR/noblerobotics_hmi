import sys
from pathlib import Path
from unittest.mock import Mock
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src/smartwheelchair/scripts'))
from backend.agent.door_detail import refine_handles


def test_focused_handle_can_protrude_outside_projected_leaf_outline():
    rgb = np.zeros((120, 160, 3), dtype=np.uint8)
    depth = np.full(rgb.shape[:2], 2.)
    depth[48:64, 128:132] = 1.86
    k = np.array([[80.,0.,80.], [0.,80.,60.], [0.,0.,1.]])
    transform = np.array([[0.,0.,1.,0.], [-1.,0.,0.,0.], [0.,-1.,0.,1.2], [0.,0.,0.,1.]])
    prior = {'bbox':[.2,.1,.8,.9], 'state':'unknown', 'proposal_origin':'rgbd_reprojection',
             'support_polygon':[[.2,.1],[.8,.1],[.8,.9],[.2,.9]]}
    answer = {'answer':{'candidate':'pull_handle', 'handle_bbox':[.50,.32,.59,.66], 'description':'Puxador vertical.'}}
    inspect = Mock(return_value=answer)
    inputs = dict(depth=depth, k=k, transform=transform, require_unique_component=True)

    assert refine_handles(rgb, [prior], inspect, **inputs) == ([], [])
    inspect.assert_not_called()
    measured = {**prior, 'prior_handle_position':[1.86,-1.15,1.3]}
    proposals, details = refine_handles(rgb, [measured], inspect, **inputs)
    assert len(proposals) == len(details) == 1
    assert proposals[0]['handle_bbox'] == [128/160,48/120,132/160,64/120]

    wrong_location = {**measured, 'prior_handle_position':[1.86,-.7,1.3]}
    assert refine_handles(rgb, [wrong_location], inspect, **inputs) == ([], [])
    inspect.assert_called_once()

    # Clipping a long jamb to the search height must not turn it into a bar.
    inspect.reset_mock()
    depth[:,128:132] = 1.86
    assert refine_handles(rgb, [measured], inspect, **inputs) == ([], [])
    inspect.assert_not_called()


def test_crop_coordinates_return_to_original_sensor_image_without_claiming_door_state():
    image=np.zeros((480,640,3),np.uint8)
    proposal={'bbox':[.25,.2,.75,.8],'state':'unknown','kind':'unknown','handle_bbox':None}
    reply={'answer':{'candidate':'pull_handle','handle_bbox':[.65,.4,.7,.6],'description':'Uma barra fixada.'}}
    inspect=Mock(return_value=reply)
    proposals,evidence=refine_handles(image,[proposal],inspect)
    assert proposal['handle_bbox'] is None and proposals[0]['state']=='unknown'
    x0,y0,x1,y1=evidence[0]['crop_pixels']
    expected=[(x0+.65*(x1-x0))/640,(y0+.4*(y1-y0))/480,
        (x0+.7*(x1-x0))/640,(y0+.6*(y1-y0))/480]
    assert np.allclose(proposals[0]['handle_bbox'],expected)
    assert 'accepted_handle_bbox' in evidence[0] and inspect.call_count==1


def test_refinement_is_bounded_and_unknown_missing_or_ambiguous_detail_never_authorizes():
    image=np.zeros((480,640,3),np.uint8)
    proposal={'bbox':[.25,.2,.75,.8],'state':'closed','handle_bbox':None}
    inspect=Mock(return_value={'answer':{'candidate':'uncertain','handle_bbox':None,'description':'Incerto.'}})
    out,evidence=refine_handles(image,[proposal]*4,inspect)
    assert inspect.call_count==2 and len(evidence)==2 and all(p['handle_bbox'] is None for p in out)
    detail={'candidate':'pull_handle','handle_bbox':None,'description':'Resposta inconsistente.'}
    out,_=refine_handles(image,[proposal],Mock(return_value={'answer':detail}))
    assert out[0]['handle_bbox'] is None
    out,_=refine_handles(image,[proposal],Mock(side_effect=TimeoutError))
    assert out[0]==proposal


def test_invalid_and_open_proposals_do_not_consume_inference():
    inspect=Mock(side_effect=AssertionError('Unexpected model call'))
    proposals=[{'bbox':[0,0,1,1],'state':'open'}, {'bbox':[float('nan'),0,1,1],'state':'unknown'}]
    refine_handles(np.zeros((480,640,3),np.uint8),proposals,inspect)
    inspect.assert_not_called()


def test_explicit_negative_detail_removes_original_handle_hypothesis():
    proposal={'bbox':[.2,.1,.8,.9],'state':'unknown','handle_bbox':[.55,.4,.57,.6]}
    result,_=refine_handles(np.zeros((480,640,3),np.uint8),[proposal],Mock(return_value={
        'answer':{'candidate':'other','handle_bbox':None,'description':'Um perfil da folha, não um puxador.'}}))
    assert result[0]['handle_bbox'] is None
    assert proposal['handle_bbox'] is not None


def test_geometric_detail_requires_visual_agreement_and_keeps_uncertain_state():
    from unittest.mock import patch
    image=np.zeros((480,640,3),np.uint8)
    proposal={'bbox':[.2,.1,.8,.9],'state':'unknown','handle_bbox':None}
    candidate={'bbox':[.55,.4,.57,.6],'source':'rgbd_protrusion_candidate'}
    reply={'answer':{'candidate':'pull_handle','handle_bbox':[.4,.1,.6,.9],'description':'Barra saliente.'}}
    with patch('nara_closed_doors.handle_candidates',return_value=[candidate]):
        result,evidence=refine_handles(image,[proposal],Mock(return_value=reply),depth=np.ones((480,640)),k=np.eye(3),transform=np.eye(4))
        assert result[0]['handle_bbox'] is not None and result[0]['state']=='unknown'
        assert evidence[0]['geometric_candidate']==candidate
        result,_=refine_handles(image,[proposal],Mock(return_value={'answer':{'candidate':'uncertain','handle_bbox':None,'description':'Incerto.'}}),depth=np.ones((480,640)),k=np.eye(3),transform=np.eye(4))
        assert result[0]['handle_bbox'] is None


def test_partial_visual_box_labels_the_whole_measured_component_without_moving_grip_centre():
    from unittest.mock import patch
    image=np.zeros((480,640,3),np.uint8)
    proposal={'bbox':[.2,.1,.8,.9],'state':'unknown','handle_bbox':None}
    candidate={'bbox':[.55,.4,.57,.6],'source':'rgbd_protrusion_candidate'}
    def inspect(encoded):
        # Same crop calculation as the published evidence, expressed here in
        # sensor pixels: the model sees the upper 55% of the measured bar.
        height=.2*1.15;cx=.56;cy=.5;half_width=height*480/640*.7
        x0=int((cx-half_width)*640);x1=math.ceil((cx+half_width)*640)
        y0=int((cy-height)*480);y1=math.ceil((cy+height)*480)
        box=[(.55*640-x0)/(x1-x0),(.4*480-y0)/(y1-y0),
             (.57*640-x0)/(x1-x0),(.51*480-y0)/(y1-y0)]
        return {'answer':{'candidate':'pull_handle','handle_bbox':box,'description':'Parte superior de uma barra.'}}
    import math
    with patch('nara_closed_doors.handle_candidates',return_value=[candidate]):
        result,_=refine_handles(image,[proposal],inspect,depth=np.ones((480,640)),k=np.eye(3),transform=np.eye(4))
    assert np.allclose(result[0]['handle_bbox'],candidate['bbox'])


def test_metric_handle_detail_keeps_a_square_crop_at_the_sensor_edge():
    import base64
    import cv2
    from unittest.mock import patch
    proposal={'bbox':[.5,.2,1.,.9],'state':'closed','handle_bbox':None}
    candidate={'bbox':[.95,.45,.97,.65],'source':'rgbd_protrusion_candidate'}
    image=np.zeros((480,640,3),np.uint8)
    def inspect(encoded):
        crop=cv2.imdecode(np.frombuffer(base64.b64decode(encoded),dtype=np.uint8),cv2.IMREAD_COLOR)
        assert crop.shape[:2]==(640,640)
        return {'answer':{'candidate':'pull_handle','handle_bbox':[0.,0.,1.,1.],'description':'Barra saliente.'}}
    with patch('nara_closed_doors.handle_candidates',return_value=[candidate]):
        proposals,evidence=refine_handles(image,[proposal],inspect,depth=np.ones((480,640)),k=np.eye(3),transform=np.eye(4))
    assert proposals[0]['handle_bbox']==candidate['bbox'],evidence
    x0,y0,x1,y1=evidence[0]['crop_pixels']
    assert x1==640 and x1-x0==y1-y0


def test_perspective_mask_is_used_through_refinement_and_metric_storage():
    from pathlib import Path
    from nara_closed_doors import ClosedDoorObservations
    saved=np.load(Path(__file__).parent/'fixtures/handle_perspective_support.npz')
    depth,k,transform=[saved[name] for name in ('depth','k','transform')]
    image=np.zeros((*depth.shape,3),np.uint8)
    proposal={'bbox':saved['bbox'].tolist(),'support_polygon':saved['support_polygon'].tolist(),
              'state':'unknown','handle_bbox':None}
    for candidate in ('pull_handle','other','uncertain'):
        answer={'candidate':candidate,'handle_bbox':[0.,0.,1.,1.] if candidate=='pull_handle' else None,
                'description':'Focused classification only, not movement authority.'}
        result,evidence=refine_handles(image,[proposal],Mock(return_value={'answer':answer}),depth=depth,k=k,transform=transform)
        assert len(evidence)==1 and evidence[0].get('geometric_candidate')
        memory=ClosedDoorObservations(clock=lambda:1.)
        memory.add(result,(image,depth,k,transform,1.,1.),{'x':0.,'y':0.,'yaw':0.,'frame_id':'map'},'recorded-frame')
        door=memory.snapshot()[0]
        assert bool(door['handle'])==(candidate=='pull_handle')
        if door['handle']:assert door['handle']['multi_view_count']==1
        assert not door['traversable']



def test_reprojected_context_does_not_override_a_current_open_door():
    from backend.agent.door_detail import augment_door_proposals
    prior={'bbox':[.2,.1,.8,.9],'handle_bbox':[.55,.4,.57,.6],'state':'unknown',
           'proposal_origin':'rgbd_reprojection'}
    current={'bbox':[.21,.1,.81,.9],'state':'open','handle_bbox':None}
    assert augment_door_proposals([current],[prior])==[current]
    assert augment_door_proposals([],[prior])==[prior]


def test_reprojection_crops_require_fresh_visual_confirmation_and_consume_the_same_budget():
    prior={'bbox':[.2,.1,.8,.9],'handle_bbox':[.55,.4,.57,.6],'state':'unknown',
           'proposal_origin':'rgbd_reprojection'}
    image=np.zeros((480,640,3),np.uint8)
    inspect=Mock(return_value={'answer':{'candidate':'uncertain','handle_bbox':None,'description':'Incerto.'}})
    out,evidence=refine_handles(image,[prior]*4,inspect)
    assert out==[] and inspect.call_count==2 and len(evidence)==2
    out,_=refine_handles(image,[prior],Mock(return_value={'answer':{'candidate':'other','handle_bbox':None,'description':'Outra estrutura.'}}))
    assert out[0]['handle_bbox'] is None and out[0]['handle_evaluation']=='other'


def test_positive_word_without_overlap_does_not_renew_a_reprojected_handle():
    from unittest.mock import patch
    prior={'bbox':[.2,.1,.8,.9],'handle_bbox':[.55,.4,.57,.6],'state':'unknown',
           'proposal_origin':'rgbd_reprojection'}
    candidate={'bbox':[.55,.4,.57,.6],'source':'rgbd_protrusion_candidate'}
    answer={'candidate':'pull_handle','handle_bbox':[0.,0.,.05,.05],
            'description':'Uma peça em outro canto do recorte.'}
    with patch('nara_closed_doors.handle_candidates',return_value=[candidate]):
        out,_=refine_handles(np.zeros((480,640,3),np.uint8),[prior],Mock(return_value={'answer':answer}),
            depth=np.ones((480,640)),k=np.eye(3),transform=np.eye(4))
    assert out==[], 'A positive label of another component is not confirmation of this prior handle'
