"""Local crop tracking is continuous, bounded and never robot authority."""
import sys,copy
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src/smartwheelchair/scripts'))
from nara_local_observation import local_observation,local_tracking_context


def test_recorded_side_view_uses_current_depth_corroborated_local_region():
    import json
    from nara_closed_doors import ClosedDoorObservations,handle_candidates
    folder=Path(__file__).parent/'fixtures'
    raw=np.load(folder/'handle_local_region.npz',allow_pickle=False)
    meta=json.loads((folder/'handle_local_region.json').read_text())
    packet=(np.zeros((*raw['depth'].shape,3),np.uint8),raw['depth'],raw['k'],raw['transform'],
            float(raw['stamp']),float(raw['received_monotonic_s']))
    memory=ClosedDoorObservations(clock=lambda:packet[-1]+1.)
    memory.entries=[copy.deepcopy(meta['prior'])]
    before=copy.deepcopy(memory.entries);target=meta['prior']['id']
    regions=memory.region_candidates(packet,meta['capture'],expected_door_id=target,localized=True)
    assert len(regions)==1
    assert regions[0]['depth_agreement_fraction']>=.70
    candidates=handle_candidates(*packet[1:4],regions[0]['bbox'],support_polygon=regions[0]['support_polygon'])
    assert len(candidates)==1, 'Current narrow protrusion must remain in the inspection crop'
    assert regions[0]['reprojection_basis']=='odometry'
    assert memory.entries==before, 'A crop proposal cannot renew semantics or geometry'
    assert not any(k in regions[0] for k in ['handle_bbox','multi_view_count','traversable','state'])
    assert memory.region_candidates(packet,meta['capture'],expected_door_id=target,localized=False)==[]
    # Replaced/occluded current depth cannot inherit the old geometry.
    changed=(packet[0],np.full_like(packet[1],7.),*packet[2:])
    assert memory.region_candidates(changed,meta['capture'],expected_door_id=target,localized=True)==[]


def test_abstention_keeps_crop_hint_without_refreshing_stamp_or_handle_authority():
    from test_targeted_door_region import fixture as memory_fixture
    memory,packet,capture=memory_fixture()
    _,_,local_capture,local_packet=fixture()
    hint=local_observation(*fixture()[:2],local_packet,local_capture)
    memory.entries[0]['local_observation']=copy.deepcopy(hint)
    proposal={'bbox':[.2,.1,.8,.9],'state':'unknown','kind':'unknown'}
    memory.add([proposal],packet,capture,'abstention')
    assert memory.entries[0]['local_observation']==hint
    assert memory.entries[0]['handle'] is None
    assert memory.entries[0]['handle_views']==[]
    # Explicit rejection removes the hint; it cannot survive a new negative.
    memory.add([{**proposal,'handle_evaluation':'other'}],packet,capture,'negative')
    assert memory.entries[0]['local_observation'] is None
    memory.entries[0]['local_observation']=copy.deepcopy(hint)
    assert memory.reject_handle(memory.entries[0]['id'],stamp_s=packet[4]+1.,reason='current_visual_region_open')
    assert memory.entries[0]['local_observation'] is None


def fixture():
    optical=np.array([[0.,0,1.,0],[-1.,0,0,0],[0,-1.,0,1.2],[0,0,0,1.]])
    points=np.array([[2.,-.04,.8],[2.,.04,.8],[2.,.04,1.5],[2.,-.04,1.5]])
    support={'position':[2.,0.,1.15],'normal':[-1.,0.,0.],'surface_outline_3d':points.tolist()}
    handle={'position':[1.85,0.,1.15],'points':(points+[-.15,0,0]).tolist()}
    capture={'odometry_camera':{'frame_id':'nara/odom','session_id':'test-session-123456',
        'generation':0,'stamp_s':10.,'transform':optical.tolist()}}
    packet=(None,None,None,optical,10.,1.)
    return support,handle,capture,packet


def test_current_optical_points_are_preserved_across_a_global_map_jump():
    support,handle,capture,packet=fixture();old=local_observation(support,handle,packet,capture)
    assert old is not None and old['handle']['position']==handle['position']
    # New map reference is translated/rotated; odometry and the physical
    # camera observation have not changed. No simulator pose is provided.
    transform=np.array([[0.,-1.,0,4.],[1.,0.,0,-3.],[0,0,1,0],[0,0,0,1.]])
    def move(points):return (np.column_stack((points,np.ones(len(points))))@transform.T)[:,:3]
    support2={**support,'position':move([support['position']])[0].tolist(),
              'normal':(transform[:3,:3]@support['normal']).tolist(),
              'surface_outline_3d':move(support['surface_outline_3d']).tolist()}
    handle2={**handle,'position':move([handle['position']])[0].tolist(),'points':move(handle['points']).tolist()}
    later=copy.deepcopy(capture);later['odometry_camera']['stamp_s']=11.
    packet2=(*packet[:3],transform@packet[3],11.,2.)
    new=local_observation(support2,handle2,packet2,later)
    assert np.allclose(new['handle']['points'],old['handle']['points'])
    assert np.allclose(new['position'],old['position'])
    ctx=local_tracking_context(old,packet2,later)
    assert ctx is not None and ctx['basis']=='odometry'
    assert np.allclose(ctx['fixed_to_basis']@transform,np.eye(4))
    assert old['stamp_s']==10.,'No in-place renewal of historical evidence'


def test_local_evidence_expires_and_never_survives_a_different_odometry_session():
    support,handle,capture,packet=fixture();old=local_observation(support,handle,packet,capture)
    for change in [{'stamp_s':9.},{'stamp_s':71.},{'session_id':'different-session-123'},
                   {'generation':1},{'frame_id':'another-robot/odom'},{'transform':np.zeros((4,4)).tolist()}]:
        later=copy.deepcopy(capture);later['odometry_camera'].update({'stamp_s':11.,**change})
        stamp=later['odometry_camera']['stamp_s'];p=(*packet[:4],stamp,1.)
        assert local_tracking_context(old,p,later) is None
    assert local_tracking_context(old,packet,{'odometry_camera':None}) is None


def test_local_reference_requires_same_capture_time_and_rigid_finite_calibration():
    support,handle,capture,packet=fixture()
    for change in [{'stamp_s':11.},{'session_id':''},{'generation':True},
                   {'transform':np.diag([2.,1.,1.,1.]).tolist()},
                   {'transform':np.full((4,4),float('nan')).tolist()}]:
        bad=copy.deepcopy(capture);bad['odometry_camera'].update(change)
        assert local_observation(support,handle,packet,bad) is None
    assert local_observation(support,handle,packet,{}) is None
    assert local_observation(support,{**handle,'position':[float('nan'),0,0]},packet,capture) is None


def test_tracking_does_not_assert_hidden_surfaces_or_grasp_permission():
    support,handle,capture,packet=fixture();local=local_observation(support,handle,packet,capture)
    assert local['scope']=='short_term_crop_proposal_only'
    assert not any(key in local for key in ['traversable','grasp','consent','multi_view_count'])
    assert local['handle']['points']==handle['points']


def test_capture_gets_odometry_directly_from_same_camera_frame_and_timestamp():
    import threading,time
    from types import SimpleNamespace
    from unittest.mock import Mock,patch
    from nara_rgbd_mapping import MappingService
    _,_,_,base=fixture()
    camera=base[3]
    # Global body and packet may already refer to different graph revisions.
    # Local camera TF must not be reconstructed by canceling those matrices.
    moved=np.eye(4);moved[0,3]=50.
    for source,raw in [('test/camera_optical_frame',camera),('test/camera_link',np.eye(4))]:
        service=MappingService.__new__(MappingService)
        service.packet=(None,np.full((20,20),2.),np.array([[20.,0,10],[0,20.,10],[0,0,1.]]),
                        moved@camera,10.,time.monotonic())
        service.lock=threading.RLock();service.packet_source=(service.packet,source)
        service.persistence_status={};service.node=SimpleNamespace(robot_codename='test')
        service.memory=SimpleNamespace(reserve=Mock(return_value='region'))
        service._associate=Mock();service.slam_poses={};service.fixed_frame='custom/map'
        service.odometry_session_id='current-session';service.generation=4
        service.tf=SimpleNamespace(lookup_transform=Mock(side_effect=[np.eye(4),raw]))
        with patch('nara_rgbd_mapping.transform_matrix',side_effect=lambda matrix:matrix):
            packet,capture=service._prepare_capture()
        assert packet is service.packet and len(packet)==6
        assert np.allclose(capture['odometry_camera']['transform'],camera if 'optical' in source else np.array(
            [[0.,0,1.,0],[-1.,0,0,0],[0,-1.,0,0],[0,0,0,1.]]))
        assert capture['odometry_camera']['generation']==4
        queries=service.tf.lookup_transform.call_args_list
        assert queries[1].args[:2]==('noblenara/test/odom',source)
        assert all(query.args[2].nanoseconds==10_000_000_000 for query in queries)
        assert local_observation(*fixture()[:2],packet,capture) is not None
        # A source belonging to a different packet must never be substituted.
        service.packet_source=(base,source)
        service.tf.lookup_transform=Mock(return_value=np.eye(4))
        with patch('nara_rgbd_mapping.transform_matrix',side_effect=lambda matrix:matrix):
            _,missing=service._prepare_capture()
        assert 'odometry_camera' not in missing
        assert missing['local_tracking']=='unavailable_same_stamp_odometry'
