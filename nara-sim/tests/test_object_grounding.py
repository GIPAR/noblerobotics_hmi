import numpy as np
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src/smartwheelchair/scripts'))

from nara_mapping import RGBDMap
from nara_object_grounding import instance_patch,overlapping_instances,rebased_instance
from nara_detection_preview import project_grounded_objects,merge_object_previews


def observation():
    rgb=np.full((120,160,3),120,np.uint8);rgb[35:85,55:105]=[210,60,85]
    depth=np.full((120,160),4.,np.float32);depth[35:85,55:105]=2.
    k=np.array([[100.,0,80],[0,100.,60],[0,0,1.]])
    transform=np.array([[0.,0,1,0],[-1.,0,0,0],[0,-1.,0,1.],[0,0,0,1.]])
    return rgb,depth,k,transform,[.28,.22,.72,.78]


def test_segmented_foreground_is_metric_not_the_background_in_a_box():
    rgb,depth,k,tf,box=observation();patch=instance_patch(rgb,depth,k,tf,box)
    assert patch is not None
    assert np.isclose(patch['position'][0],2.,atol=.01)
    assert patch['boundary_depth_support']>.25
    assert len(patch['points'])<=180
    assert patch['extent_status']=='visible_surface_only'
    assert patch['semantic_class_verified'] is False


def test_two_gazebo_chairs_keep_measured_surfaces_across_rng_state_and_box_order():
    import json
    import cv2

    fixture = Path(__file__).with_name('fixtures') / 'furnished_chairs_rgbd.npz'
    with np.load(fixture, allow_pickle=False) as capture:
        args = tuple(capture[k] for k in ('rgb', 'depth', 'k', 'transform'))
        pose = json.loads(str(capture['capture']))
        boxes = capture['boxes']
    reference = None
    for seed in (0, 1, 7, 17, 37, 412):
        cv2.setRNGSeed(seed)
        order = (0, 1) if seed % 2 else (1, 0)
        patches = {i:instance_patch(*args, boxes[i], capture=pose) for i in order}
        assert all(patches.values())
        positions = [patches[i]['position'] for i in range(2)]
        assert np.linalg.norm(np.asarray(positions[0]) - positions[1]) > 1.
        if reference is None:
            reference = positions
        assert positions == reference


def test_painted_wall_and_floor_or_missing_depth_do_not_create_instances():
    rgb,depth,k,tf,box=observation()
    assert instance_patch(rgb,np.full_like(depth,2.),k,tf,box) is None
    slope=np.tile(2.+np.arange(depth.shape[1])*.005,(depth.shape[0],1)).astype(np.float32)
    assert instance_patch(rgb,slope,k,tf,box) is None
    assert instance_patch(rgb,np.full_like(depth,np.nan),k,tf,box) is None
    # The same image feature on the ground plane is not a standing object.
    down=np.diag([1.,-1.,-1.,1.]);down[2,3]=2.
    assert instance_patch(rgb,depth,k,down,box) is None


def test_one_box_covering_two_unconnected_depth_surfaces_is_not_an_instance():
    rgb, depth, k, transform, _ = observation()
    rgb[:] = 120
    depth[:] = 4.
    rgb[35:85,39:72] = [210,60,85]
    rgb[35:85,84:117] = [210,60,85]
    depth[35:85,39:72] = 2.
    depth[35:85,84:117] = 2.7
    assert instance_patch(rgb, depth, k, transform, [.19,.21,.79,.79]) is None
    assert instance_patch(rgb, depth, k, transform, [.22,.24,.46,.76]) is not None
    assert instance_patch(rgb, depth, k, transform, [.51,.24,.75,.76]) is not None


def test_color_does_not_define_the_object_and_self_footprint_is_not_a_landmark():
    rgb,depth,k,tf,box=observation()
    for color in ([20,180,40],[30,40,190],[230,220,205]):
        changed=rgb.copy();changed[35:85,55:105]=color
        assert instance_patch(changed,depth,k,tf,box) is not None
    tf[0,3]=-1.5
    assert instance_patch(rgb,depth,k,tf,box,capture={'x':0.,'y':0.,'yaw':0.}) is None


def test_partial_views_can_share_an_identity_but_neighbours_cannot():
    seat={'bounds_3d':[[0,0,0],[.6,.6,.15]]}
    leg={'bounds_3d':[[.5,.5,0],[.6,.6,1.]]}
    assert overlapping_instances(seat,leg)
    neighbour={'bounds_3d':[[0,.9,0],[.6,1.5,1.]]}
    assert not overlapping_instances(seat,neighbour)


def test_label_variants_keep_measured_instance_and_same_frame_does_not_confirm_it():
    rgb,depth,k,tf,box=observation();mapping=RGBDMap()
    proposals=[{'label':label,'bbox':box,'source':'vlm_rgbd_instance'}
               for label in ('cadeira','cadeira azul','chair')]
    rows=mapping.add_proposals(proposals,depth,k,tf,'vision','map',1.,rgb=rgb)
    assert len(rows)==1
    assert rows[0]['observations']==1
    assert set(rows[0]['label_aliases'])=={'cadeira','cadeira azul','chair'}
    assert len(mapping.objects)==1
    obj=mapping.objects[0]
    assert len(obj['instance_evidence'])==1
    assert obj['semantic_status']=='vlm_proposal'
    assert set(obj['label_aliases'])=={'cadeira','cadeira azul','chair'}


def test_inventory_distinguishes_a_material_or_surface_from_an_object_made_of_it():
    rgb, depth, k, transform, box = observation()
    mapping = RGBDMap()
    proposals = [
        {'label': label, 'bbox': box, 'source': source}
        for label, source in (
            ('concreto', 'vlm_rgbd_instance'),
            ('Uma parede de concreto', 'vlm_rgbd_instance'),
            ('pared gris', 'vlm_rgbd_instance'),
            ('door frame', 'detector'),
            ('banco de concreto', 'vlm_rgbd_instance'),
        )
    ]
    objects = mapping.add_proposals(proposals, depth, k, transform, 'vision', 'map', 1.0, rgb=rgb)
    assert [obj['label'] for obj in objects] == ['banco de concreto']
    assert objects[0]['label_aliases'] == ['banco de concreto']
    assert mapping.surface_objects()[0]['label'] == 'banco de concreto'


def test_legacy_material_landmark_is_hidden_without_reusing_or_erasing_its_id():
    rgb, depth, k, transform, box = observation()
    mapping = RGBDMap()
    proposal = {'label': 'banco', 'bbox': box, 'source': 'vlm_rgbd_instance'}
    original, = mapping.add_proposals([proposal], depth, k, transform, 'vision', 'map', 1.0, rgb=rgb)
    mapping.objects = [{**original, 'label': 'concreto', 'label_aliases': ['concreto']}]

    assert not mapping.surface_objects()
    obj, = mapping.add_proposals([proposal], depth, k, transform, 'vision', 'map', 2.0, rgb=rgb)
    assert obj['id'] != original['id']
    assert [row['label'] for row in mapping.snapshot(inventory_only=True)['objects']] == ['banco']
    assert [row['label'] for row in mapping.snapshot()['objects']] == ['concreto', 'banco']


def test_missing_box_centre_can_use_observed_foreground_without_fabricated_depth_iqr():
    rgb,depth,k,tf,box=observation();depth[39:81,58:102]=np.nan
    mapping=RGBDMap()
    rows=mapping.add_proposals([{'label':'cadeira','bbox':box,'source':'vlm_rgbd_instance'}],depth,k,tf,'vision','map',1.,rgb=rgb)
    assert len(rows)==1
    assert rows[0]['depth_iqr_m'] is None
    assert rows[0]['instance_evidence'][0]['pixel_support']>16


def test_conflicting_labels_on_the_same_measured_surface_keep_identity_and_disagreement():
    rgb,depth,k,tf,box=observation();mapping=RGBDMap()
    for stamp,label in enumerate(('cadeira','poltrona','sofa')):
        mapping.add_proposals([{'label':label,'bbox':box,'source':'vlm_rgbd_instance'}],
            depth,k,tf,'vision','map',float(stamp),rgb=rgb)
    assert len(mapping.objects)==1
    assert mapping.objects[0]['label_conflict'] is True
    assert set(mapping.objects[0]['label_aliases'])=={'cadeira','poltrona','sofa'}
    assert mapping.objects[0]['semantic_status']=='vlm_proposal'


def test_table_edge_and_unresolved_support_do_not_create_chair_landmarks():
    from unittest.mock import patch

    rgb, depth, k, transform, _ = observation()
    table_box, fragment_box, chair_box = [.1, .1, .8, .8], [.2, .2, .4, .6], [.45, .25, .65, .6]
    proposals = [{'label':'cadeira','bbox':fragment_box,'source':'vlm_rgbd_instance'},
                 {'label':'cadeira','bbox':chair_box,'source':'vlm_rgbd_instance'},
                 {'label':'mesa','bbox':table_box,'source':'vlm_rgbd_surface'}]
    for fragment in ('edge', 'support'):
        for degrees in (0, 37):
            c, s = np.cos(np.deg2rad(degrees)), np.sin(np.deg2rad(degrees))
            rotation = np.array([[c,s,0.],[-s,c,0.],[0.,0.,1.]])
            def points(x, y, z):
                cloud=np.stack(np.meshgrid(x,y,z,indexing='ij'),axis=-1).reshape(-1,3) @ rotation
                return cloud + [3.,2.,0.]

            def instance(cloud):
                return {'points':cloud.tolist(), 'position':np.median(cloud,axis=0).tolist(),
                        'bounds_3d':[cloud.min(0).tolist(),cloud.max(0).tolist()]}

            table = points(np.linspace(-.9,.9,12),np.linspace(-.5,.5,9),[.83])
            edge = points(np.linspace(-.3,.3,21),[-.533],np.linspace(.76,.83,5))
            support = points(np.linspace(.63,.70,4),np.linspace(-.37,-.30,4),np.linspace(.22,.66,12))
            chair = points(np.linspace(-.55,-.10,8),[-.48,-.44],np.linspace(.43,.68,12))
            source = {'edge':edge,'support':support}[fragment]
            mapping = RGBDMap()
            with (patch('nara_object_surfaces.horizontal_patch',return_value={'points':table.tolist()}),
                  patch('nara_object_grounding.instance_patch',
                        side_effect=lambda *args,**kwargs: instance(source if args[4]==fragment_box else chair))):
                rows=mapping.add_proposals(proposals,depth,k,transform,'vision','map',1.,rgb=rgb)
                assert sorted(obj['label'] for obj in rows)==['cadeira','mesa']
                assert next(obj for obj in rows if obj['label']=='cadeira')['bbox']==chair_box
                assert len(mapping.surface_objects())==2
                isolated = RGBDMap().add_proposals(proposals[:1],depth,k,transform,'vision','map',1.,rgb=rgb)
                assert len(isolated)==1
                assert isolated[0]['semantic_status']=='vlm_proposal'


def test_conflicting_labels_need_shared_points_not_just_overlapping_bounds():
    from nara_object_grounding import shared_surface_support
    a=np.column_stack((np.zeros(20),np.linspace(0,.5,20),np.ones(20)*.8))
    b=a.copy();b[:,0]=.4
    left={'points':a.tolist(),'bounds_3d':[[0,0,0],[.6,.6,1.]]}
    right={'points':b.tolist(),'bounds_3d':left['bounds_3d']}
    assert overlapping_instances(left,right)
    assert shared_surface_support(left,right)==0.
    mapping=RGBDMap();mapping.objects=[{'id':'a','label':'cadeira','x':0.,'y':.25,'z':.8,'instance_evidence':[left]}]
    assert mapping.find_correspondence('poltrona',[.4,.25,.8],instance=right) is None


def test_revisited_chair_matches_measured_surface_over_order_of_saved_chairs(tmp_path):
    from nara_map_store import MapStore

    y = np.linspace(0., .5, 20)
    common_bounds = [[0., 0., .2], [.6, .5, .9]]
    left = {'points': np.c_[np.zeros_like(y), y, np.full_like(y, .5)].tolist(), 'bounds_3d': common_bounds}
    right = {'points': np.c_[np.full_like(y, .5), y, np.full_like(y, .5)].tolist(), 'bounds_3d': common_bounds}
    landmark = {'label': 'cadeira', 'y': .25, 'z': .5}
    snapshot = {'frame_id': 'map', 'objects': [
        {**landmark, 'id': 'chair-a', 'x': 0., 'instance_evidence': [left]},
        {**landmark, 'id': 'chair-b', 'x': .5, 'instance_evidence': [right]},
    ]}
    world = tmp_path/'world.sdf'
    world.write_text('<sdf/>')
    store = MapStore(tmp_path/'maps', 'map', world)
    store.save(snapshot)
    restored = MapStore(tmp_path/'maps', 'map', world).load()
    mapping = RGBDMap()
    mapping.objects = restored['objects']

    assert mapping.find_correspondence('cadeira', [.5, .25, .5], instance=right)['id'] == 'chair-b'
    mapping.objects.reverse()
    assert mapping.find_correspondence('cadeira', [0., .25, .5], instance=left)['id'] == 'chair-a'


def test_chair_fragments_from_two_gazebo_views_require_a_measured_connection():
    import json
    from nara_mapping import project_pixels

    fixture = Path(__file__).with_name('fixtures') / 'chair_complementary_surfaces.npz'
    with np.load(fixture, allow_pickle=False) as capture:
        anchors = {int(k): v for k, v in json.loads(str(capture['anchors'])).items()}

        def observe(mapping, *, remove_connection=False):
            mapping.objects = json.loads(str(capture['objects']))[::-1]
            rgb, depth, k, transform = (capture[key] for key in ('rgb', 'depth', 'k', 'transform'))
            if remove_connection:
                v, u = np.mgrid[:depth.shape[0], :depth.shape[1]]
                valid = np.isfinite(depth) & (depth > 0) & (depth < 8)
                points = project_pixels(u[valid], v[valid], depth[valid], k, transform)
                # Cut the measured band between the short side and the top
                # of the backrest in the original capture frame.
                band = (points[:, 1] > 2.405) & (points[:, 1] < 2.49)
                depth[v[valid][band], u[valid][band]] = np.nan
            return mapping.add_proposals(json.loads(str(capture['proposals'])),
                        depth, k, transform, 'vision', 'map', float(capture['stamp']),
                        capture=json.loads(str(capture['pose'])), rgb=rgb, anchor_poses=anchors)

        mapping = RGBDMap()
        initial = json.loads(str(capture['objects']))
        chairs = sorted((o for o in initial if o['label'] == 'cadeira'), key=lambda obj: obj['x'])
        assert len(chairs) == 2
        matched = [o['id'] for o in observe(mapping) if o['label'] == 'cadeira']
        assert matched == [chairs[0]['id']]
        assert len(mapping.objects) == 3

        disconnected = RGBDMap()
        result = [o for o in observe(disconnected, remove_connection=True) if o['label'] == 'cadeira']
        assert result and all(o['id'] not in {chair['id'] for chair in chairs} for o in result)


def test_same_tabletop_can_survive_detector_bench_label_without_confirming_a_class():
    rgb,depth,k,tf,box=observation();patch=instance_patch(rgb,depth,k,tf,box)
    mapping=RGBDMap();mapping.objects=[{'id':'a','label':'banco','x':2.,'y':0.,'z':1.,'instance_evidence':[patch]}]
    assert mapping.find_correspondence('mesa',patch['position'],surface={'points':patch['points']})['id']=='a'


def test_current_depth_and_camera_pose_control_projection_not_old_image_boxes():
    rgb,depth,k,tf,box=observation();surface=instance_patch(rgb,depth,k,tf,box)
    obj={'id':'chair-1','label':'cadeira','x':2.,'y':0.,'semantic_status':'multi_view_supported','instance_evidence':[surface]}
    now=time.monotonic();packet=(rgb,depth,k,tf,1.,now)
    old=project_grounded_objects([obj],packet,now)
    assert len(old)==1
    assert not project_grounded_objects([obj],packet,now+1.)
    blocked=list(packet);blocked[1]=np.full_like(depth,.8)
    assert not project_grounded_objects([obj],blocked,now)
    shifted=list(packet);shifted[3]=tf.copy();shifted[3][1,3]=.2
    shifted[1]=np.full_like(depth,4.);shifted[1][35:85,65:115]=2.
    current=project_grounded_objects([obj],shifted,now)
    assert len(current)==1
    assert current[0]['bbox'][0]>old[0]['bbox'][0]+.04


def test_single_view_geometry_can_be_displayed_as_hypothesis_without_confirming_a_landmark():
    rgb,depth,k,tf,box=observation();surface=instance_patch(rgb,depth,k,tf,box)
    obj={'id':'observed-1','label':'objeto de classe nova','x':2.,'y':0.,
         'semantic_status':'vlm_proposal','instance_evidence':[surface]}
    now=time.monotonic();packet=(rgb,depth,k,tf,1.,now)
    assert not project_grounded_objects([obj],packet,now)
    shown=project_grounded_objects([obj],packet,now,include_single_view=True)
    assert len(shown)==1 and shown[0]['source']=='rgbd_single_view'
    assert obj['semantic_status']=='vlm_proposal'
    blocked=list(packet);blocked[1]=np.full_like(depth,.8)
    assert not project_grounded_objects([obj],blocked,now,include_single_view=True)


def test_recorded_small_instance_recovers_supported_foreground_across_color_segmentation_seeds():
    import json,cv2
    with np.load(Path(__file__).parent/'fixtures/distant_instance_crop.npz',allow_pickle=False) as d:
        for seed in (0,1,7,37):
            cv2.setRNGSeed(seed)
            surface=instance_patch(d['rgb'],d['depth'],d['k'],d['transform'],d['bbox'],capture=json.loads(str(d['capture'])))
            assert surface is not None
            # The foreground surface has hundreds of measured pixels; the
            # erroneous background strip contained only 59 in this capture.
            assert surface['pixel_support']>=200
            assert surface['boundary_depth_support']>=.25
            assert not surface['semantic_class_verified']


def test_depth_supported_instance_does_not_depend_on_the_simulator_object_color():
    import json
    with np.load(Path(__file__).parent/'fixtures/distant_instance_crop.npz',allow_pickle=False) as d:
        neutral=np.full_like(d['rgb'],128)
        surface=instance_patch(neutral,d['depth'],d['k'],d['transform'],d['bbox'],capture=json.loads(str(d['capture'])))
        assert surface is not None
        plane=np.full_like(d['depth'],6.)
        assert instance_patch(neutral,plane,d['k'],d['transform'],d['bbox']) is None


def test_compact_snapshot_keeps_raw_surface_evidence_for_persistence():
    rgb,depth,k,tf,box=observation();mapping=RGBDMap()
    mapping.add_proposals([{'label':'cadeira','bbox':box,'source':'vlm_rgbd_instance'}],depth,k,tf,'vision','map',1.,rgb=rgb)
    compact=mapping.snapshot(include_surface_points=False)['objects'][0]
    assert 'points' not in compact['instance_evidence'][0]
    assert mapping.snapshot()['objects'][0]['instance_evidence'][0]['points']
    assert mapping.surface_objects()[0]['instance_evidence'][0]['points']


def test_loop_closure_keeps_instance_identity_and_original_capture_geometry():
    rgb,depth,k,tf,box=observation();mapping=RGBDMap()
    anchor={'id':7,'pose':{'x':0.,'y':0.,'yaw':0.}}
    proposal=[{'label':'cadeira','bbox':box,'source':'vlm_rgbd_instance'}]
    mapping.add_proposals(proposal,depth,k,tf,'vision','map',1.,rgb=rgb,capture={'slam_anchor':anchor})
    original=mapping.objects[0]['instance_evidence'][0]['position'].copy()
    # Rigid correction applied to both observed camera and landmark position.
    correction=np.array([[0.,-1,0,4.],[1.,0,0,-3.],[0,0,1,0],[0,0,0,1.]])
    poses={7:{'x':4.,'y':-3.,'yaw':np.pi/2}}
    current=rebased_instance(mapping.objects[0]['instance_evidence'][0],poses)
    mapping.objects[0].update(zip(('x','y','z'),current['position']))
    mapping.add_proposals(proposal,depth,k,correction@tf,'vision','map',2.,rgb=rgb,anchor_poses=poses)
    assert len(mapping.objects)==1
    assert len(mapping.objects[0]['instance_evidence'])==2
    assert mapping.objects[0]['instance_evidence'][0]['position']==original


def test_inflight_capture_and_older_surfaces_use_the_same_optimized_slam_frame():
    rgb,depth,k,tf,box=observation();mapping=RGBDMap()
    capture={'slam_anchor':{'id':7,'pose':{'x':0.,'y':0.,'yaw':0.}}}
    proposal=[{'label':'cadeira','bbox':box,'source':'vlm_rgbd_instance'}]
    mapping.add_proposals(proposal,depth,k,tf,'vision','map',1.,rgb=rgb,capture=capture)
    # SLAM corrected the graph while the next frozen image was in inference.
    mapping.add_proposals(proposal,depth,k,tf,'vision','map',2.,rgb=rgb,capture=capture,
        anchor_poses={7:{'x':4.,'y':-3.,'yaw':np.pi/2}})
    assert len(mapping.objects)==1
    assert mapping.objects[0]['instance_evidence'][0]['position']==mapping.objects[0]['instance_evidence'][1]['position']


def test_detector_and_grounded_view_do_not_draw_two_boxes_on_the_same_chair():
    measured={'id':'chair-1','label':'cadeira azul','bbox':[.2,.2,.6,.8],'source':'rgbd_multiview'}
    detector={'label':'chair','bbox':[.21,.21,.61,.81],'confidence':.8}
    assert merge_object_previews([detector],[measured])==[measured]
    separate={**detector,'bbox':[.7,.2,.9,.8]}
    assert len(merge_object_previews([separate],[measured]))==2


def test_duplicate_grounded_surfaces_draw_once_without_merging_memory_identity():
    a={'id':'old-fragment','label':'caixa de papelão','bbox':[.395,.549,.456,.600],
       'depth_m':6.8,'views':2,'source':'rgbd_single_view'}
    b={**a,'id':'new-fragment','bbox':[.410,.549,.451,.600],'views':1}
    assert merge_object_previews([],[b,a])==[a]
    # Pixel overlap alone does not prove the same measured surface.
    behind={**b,'depth_m':7.4}
    assert len(merge_object_previews([],[a,behind]))==2
    separate={**b,'bbox':[.60,.549,.651,.600]}
    assert len(merge_object_previews([],[a,separate]))==2
    unknown={**b};unknown.pop('depth_m')
    assert len(merge_object_previews([],[a,unknown]))==2


def test_vertical_wall_reveal_without_portal_metadata_is_rejected_while_freestanding_object_survives():
    rgb = np.full((240, 320, 3), 120, np.uint8)
    depth = np.full((240, 320), 4.2, np.float32)
    # Closer front wall left of x=140, vertical jamb reveal at x=140..149
    # running nearly full image height, open doorway background right of x=149.
    depth[10:230, :140] = 1.30
    depth[10:230, 140:150] = 1.46
    rgb[10:230, :140] = [140, 140, 140]
    rgb[10:230, 140:150] = [55, 85, 165]
    k = np.array([[220., 0., 160.], [0., 220., 120.], [0., 0., 1.]])
    tf = np.array([[0., 0., 1., 0.], [-1., 0., 0., 0.], [0., -1., 0., 1.2], [0., 0., 0., 1.]])
    # Small box straddling the vertical reveal strip (no portals passed).
    reveal_box = [132 / 320, 100 / 240, 162 / 320, 145 / 240]
    assert instance_patch(rgb, depth, k, tf, reveal_box) is None

    # A freestanding bounded object of the exact same appearance and depth
    # (not continuing >0.40 m vertically) IS accepted.
    fg_rgb = np.full((240, 320, 3), 120, np.uint8)
    fg_depth = np.full((240, 320), 4.2, np.float32)
    fg_rgb[100:145, 140:162] = [55, 85, 165]
    fg_depth[100:145, 140:162] = 1.46
    patch = instance_patch(fg_rgb, fg_depth, k, tf, [132 / 320, 95 / 240, 170 / 320, 150 / 240])
    assert patch is not None
    assert np.isclose(patch['position'][0], 1.46, atol=.03)


def test_confirmed_portal_jamb_surface_rejected_while_freestanding_object_beside_door_accepted():
    from nara_place_geometry import is_portal_jamb_surface

    portal = {
        'id': 'portal-1', 'frame_id': 'map', 'tracking_status': 'confirmed',
        'x': 3.13, 'y': 0.0, 'z': 1.26, 'yaw': np.pi, 'width_m': 1.80,
        'jambs': [[3.13, 0.90, 1.26], [3.13, -0.90, 1.26]],
        'frame_outline_3d': [
            [2.93, 1.10, -0.04], [2.93, 1.10, 2.42],
            [2.93, -1.08, 2.42], [2.93, -1.08, -0.05],
        ],
    }
    # Thin vertical jamb reveal right inside the left upright prism.
    xs = np.linspace(3.29, 3.34, 6)
    zs = np.linspace(1.08, 1.32, 8)
    jamb_pts = np.array([[x, 0.97, z] for x in xs for z in zs])
    jamb_patch = {'points': jamb_pts.tolist(), 'position': np.median(jamb_pts, axis=0).tolist()}
    assert is_portal_jamb_surface(jamb_patch, [portal], frame_id='map') is True
    # Unconfirmed candidate portal must not reject.
    candidate = {**portal, 'tracking_status': 'candidate'}
    assert is_portal_jamb_surface(jamb_patch, [candidate], frame_id='map') is False

    # Freestanding object 0.40 m beside the open doorway (lateral = 1.50 m,
    # or 0.40 m deeper into the room) must be accepted.
    beside_pts = jamb_pts + np.array([0.0, 0.55, 0.0])
    assert is_portal_jamb_surface({'points': beside_pts.tolist()}, [portal], frame_id='map') is False
    deep_pts = jamb_pts + np.array([0.45, 0.0, 0.0])
    assert is_portal_jamb_surface({'points': deep_pts.tolist()}, [portal], frame_id='map') is False
    # Solid 3D object with >0.04 m thickness even near jamb is not a thin planar strip.
    thick_pts = np.array([[x, y, z] for x in np.linspace(3.1, 3.3, 4)
                          for y in np.linspace(0.92, 1.04, 4) for z in np.linspace(0.5, 1.0, 4)])
    assert is_portal_jamb_surface({'points': thick_pts.tolist()}, [portal], frame_id='map') is False


def test_bimodal_box_wall_edge_does_not_override_coherent_deeper_foreground():
    rgb = np.full((240, 320, 3), 120, np.uint8)
    depth = np.full((240, 320), 5.0, np.float32)
    # Full-height near wall edge on the left third of the box.
    depth[5:235, 70:115] = 1.40
    rgb[5:235, 70:115] = [130, 130, 130]
    # Coherent freestanding chair on the right two-thirds of the box.
    depth[90:155, 118:165] = 2.60
    rgb[90:155, 118:165] = [210, 60, 85]
    k = np.array([[220., 0., 160.], [0., 220., 120.], [0., 0., 1.]])
    tf = np.array([[0., 0., 1., 0.], [-1., 0., 0., 0.], [0., -1., 0., 1.2], [0., 0., 0., 1.]])
    box = [80 / 320, 82 / 240, 175 / 320, 162 / 240]
    patch = instance_patch(rgb, depth, k, tf, box)
    assert patch is not None
    # Must ground the chair at 2.60 m, NOT the 1.40 m continuous wall strip.
    assert np.isclose(patch['position'][0], 2.60, atol=.08)


def test_connected_surfaces_is_symmetric_resolution_independent_and_handles_high_res_zed():
    from nara_object_grounding import connected_surfaces

    # Synthetic 1280x720 high-res frame with a large close-range (>240 px ROI)
    # chair backrest spanning two complementary patches connected by a bridge.
    h, w = 720, 1280
    k = np.array([[700., 0., 640.], [0., 700., 360.], [0., 0., 1.]])
    tf = np.array([[0., 0., 1., 0.], [-1., 0., 0., 0.], [0., -1., 0., 0.9], [0., 0., 0., 1.]])
    depth = np.full((h, w), 4.5, np.float32)
    # Continuous chair backrest at x=1.2 m (ROI spans >320x320 px, above old 240 px cap).
    depth[180:520, 440:800] = 1.20
    v_a, u_a = np.mgrid[200:340:5, 460:580:5]
    v_b, u_b = np.mgrid[370:500:5, 650:780:5]
    from nara_mapping import project_pixels
    pts_a = project_pixels(u_a.ravel(), v_a.ravel(), np.full(u_a.size, 1.20), k, tf)
    pts_b = project_pixels(u_b.ravel(), v_b.ravel(), np.full(u_b.size, 1.20), k, tf)
    patch_a = {'points': pts_a.tolist()}
    patch_b = {'points': pts_b.tolist()}
    assert connected_surfaces(patch_a, patch_b, depth, k, tf) is True
    assert connected_surfaces(patch_b, patch_a, depth, k, tf) is True

    # Cutting a depth gap between the two halves breaks the connection symmetrically.
    cut_depth = depth.copy()
    cut_depth[340:370, :] = np.nan
    cut_depth[:, 580:650] = np.nan
    assert connected_surfaces(patch_a, patch_b, cut_depth, k, tf) is False
    assert connected_surfaces(patch_b, patch_a, cut_depth, k, tf) is False


def test_shared_surface_support_matches_shifted_partial_views_without_aabb_overlap():
    from nara_object_grounding import shared_surface_support

    # Full chair backrest spans y=[0.0, 0.8]; shifted partial view shares a dense
    # 0.20 m overlap zone y=[0.60, 0.80] and extends to y=1.40 so Y-axis AABB
    # overlap (0.30 / 0.90 = 0.33 < 0.50) fails overlapping_instances while
    # >=55% of partial points match the shared surface within tolerance_m=0.08.
    y_full = np.linspace(0.0, 0.8, 30)
    pts_full = np.column_stack((np.zeros_like(y_full), y_full, np.full_like(y_full, 0.7)))
    pts_part = np.vstack((
        np.column_stack((np.full(18, 0.01), np.linspace(0.60, 0.80, 18), np.full(18, 0.7))),
        np.column_stack((np.full(12, 0.01), np.linspace(0.95, 1.40, 12), np.full(12, 0.7))),
    ))
    full_patch = {'points': pts_full.tolist(), 'position': np.median(pts_full, axis=0).tolist(),
                  'bounds_3d': [pts_full.min(0).tolist(), pts_full.max(0).tolist()]}
    part_patch = {'points': pts_part.tolist(), 'position': np.median(pts_part, axis=0).tolist(),
                  'bounds_3d': [pts_part.min(0).tolist(), pts_part.max(0).tolist()]}
    assert not overlapping_instances(full_patch, part_patch)
    assert shared_surface_support(full_patch, part_patch) >= .45
    mapping = RGBDMap()
    mapping.objects = [{'id': 'object-1', 'label': 'cadeira', 'x': 0., 'y': .4, 'z': .7,
                        'instance_evidence': [full_patch]}]
    assert mapping.find_correspondence('cadeira', part_patch['position'], instance=part_patch)['id'] == 'object-1'


def test_cross_label_connected_chair_fragments_bridge_and_preserve_label_conflict():
    import json

    fixture = Path(__file__).with_name('fixtures') / 'chair_complementary_surfaces.npz'
    with np.load(fixture, allow_pickle=False) as capture:
        anchors = {int(k): v for k, v in json.loads(str(capture['anchors'])).items()}
        rgb, depth, k, transform = (capture[key] for key in ('rgb', 'depth', 'k', 'transform'))
        for drifted_label in ('cadeiro', 'banco'):
            mapping = RGBDMap()
            mapping.objects = json.loads(str(capture['objects']))[::-1]
            proposals = [
                {**p, 'label': drifted_label} if p['label'] == 'cadeira' else p
                for p in json.loads(str(capture['proposals']))
            ]
            rows = mapping.add_proposals(
                proposals, depth, k, transform, 'vision', 'map', float(capture['stamp']),
                capture=json.loads(str(capture['pose'])), rgb=rgb, anchor_poses=anchors,
            )
            assert len(mapping.objects) == 3
            matched = next(o for o in mapping.objects if drifted_label in o.get('label_aliases', []))
            assert matched['label_conflict'] is True
            assert 'cadeira' in matched['label_aliases']
            assert any(r['id'] == matched['id'] for r in rows)


def test_angularly_diverse_patch_retention_preserves_oblique_view_under_repeated_front_views():
    from nara_mapping import _retain_diverse_patches

    oblique = {'stamp_s': 1.0, 'position': [2., 0., .8], 'points': [[2., 0., .8]] * 16,
               'bounds_3d': [[1.9, -.1, .7], [2.1, .1, .9]], 'capture_pose': {'x': 0., 'y': 0., 'yaw': 1.4}}
    fronts = [{'stamp_s': float(i + 2), 'position': [2., 0., .8], 'points': [[2., 0., .8]] * 16,
               'bounds_3d': [[1.9, -.1, .7], [2.1, .1, .9]], 'capture_pose': {'x': 0., 'y': 0., 'yaw': 0.0}}
              for i in range(8)]
    retained = _retain_diverse_patches([oblique, *fronts], limit=6)
    assert len(retained) == 6
    assert oblique in retained


def test_coco_portuguese_translation_parity_and_env_threshold(monkeypatch):
    from nara_object_detector import COCO, PORTUGUESE, YoloXDetector
    from nara_object_grounding import category_key

    assert set(COCO) == set(PORTUGUESE)
    for english, pt in PORTUGUESE.items():
        assert category_key(english) == category_key(pt), (english, pt)
    monkeypatch.delenv('NARA_DETECTOR_THRESHOLD', raising=False)
    assert YoloXDetector().threshold == .65
    monkeypatch.setenv('NARA_DETECTOR_THRESHOLD', '0.45')
    det = YoloXDetector()
    assert det.threshold == .45 and det.status['threshold'] == .45
    monkeypatch.setenv('NARA_DETECTOR_THRESHOLD', 'invalid')
    assert YoloXDetector().threshold == .65
