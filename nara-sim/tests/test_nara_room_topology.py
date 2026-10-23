import sys
import unittest
import math
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src/smartwheelchair/scripts'))
from nara_semantic_memory import SemanticMemory,rebase_pose
from nara_place_geometry import partition_rooms,label_at,visual_door_geometry,choose_door_inspection,object_place_label
from nara_exploration import choose_viewpoint


class RoomTopologyTest(unittest.TestCase):
    def setUp(self):
        self.meta={'origin':[-6.,-4.],'resolution':.1,'frame_id':'map'}
        self.grid=np.full((80,120),100,dtype=np.int16)
        self.grid[10:70,10:110]=0
        self.grid[:,59:61]=100;self.grid[34:46,59:61]=0

    def capture(self,x,y=0,yaw=0):return {'x':x,'y':y,'yaw':yaw,'frame_id':'map'}

    def add(self,m,x,room='galeria',region=None):
        return m.add(self.capture(x),{'room_type':room,'description':'Mesas e painéis','visible_labels':['mesa']},[],
                     'YWJj','vlm',10,lambda a,b:True,region)

    def test_two_rooms_connected_by_door_have_separate_capture_regions(self):
        m=SemanticMemory()
        for x in (-3,-2.3,-1.6,1.6,2.3,3):self.add(m,x)
        self.assertEqual(len(m.regions),1)  # reproduce the previous erroneous merge
        m.update_partition(self.grid,self.meta)
        frames=m.snapshot()['keyframes']
        self.assertNotEqual(frames[0]['region_id'],frames[-1]['region_id'])
        ids=[f['id'] for r in m.snapshot()['regions'] for f in frames if f['id'] in r['keyframe_ids']]
        self.assertEqual(len(ids),len(set(ids)));self.assertEqual(len(ids),6)

    def test_return_from_opposite_angle_preserves_room_id(self):
        m=SemanticMemory();self.add(m,-3);self.add(m,3);m.update_partition(self.grid,self.meta)
        identifier=m.keyframes[0]['region_id']
        m.track_pose((-3,0,math.pi),self.grid,self.meta)
        self.assertEqual(m.reserve(self.capture(-2.8,yaw=math.pi)),identifier)

    def test_delayed_frame_is_reassigned_by_capture_pose_after_partition(self):
        m=SemanticMemory();old=m.reserve(self.capture(-3),lambda a,b:True)
        self.add(m,-3,region=old);self.add(m,3,region=old);m.update_partition(self.grid,self.meta)
        m.track_pose((3,0,0),self.grid,self.meta)
        frame=self.add(m,-2,region=old)
        self.assertEqual(frame['region_id'],m.keyframes[0]['region_id'])
        self.assertNotEqual(frame['region_id'],m.active_region)

    def test_stale_summary_cannot_rename_a_repartitioned_place(self):
        m=SemanticMemory()
        for x in (-3,-2.3,-1.6,1.6,2.3,3):self.add(m,x)
        request=m.summary_input(m.regions[0]['id']);m.update_partition(self.grid,self.meta)
        self.assertFalse(m.apply_summary(request,{'room_type':'galeria','name':'Galeria',
                         'description':'Resumo antigo','evidence_ids':['view-1','view-2']},'llm'))

    def test_door_seen_is_not_crossed_until_plane_is_actually_traversed(self):
        m=SemanticMemory();self.add(m,-1)
        door={'x':0,'y':0,'yaw':0,'width_m':1.4,'kind':'visual_rgbd_door','state':'open'}
        m.register_doors([door],self.capture(-1),'view-1')
        m.track_pose((-.7,0,0),self.grid,self.meta)
        self.assertEqual(m.portals[0]['observed_crossings'],0)
        m.track_pose((.7,0,0),self.grid,self.meta)
        self.assertEqual(m.portals[0]['observed_crossings'],1)
        self.assertEqual(m.regions[0]['exit_portal_ids'],['portal-1'])

    def test_passing_beside_a_door_is_not_a_crossing(self):
        m=SemanticMemory();self.add(m,-1)
        m.register_doors([{'x':0,'y':0,'yaw':0,'width_m':1.2,'kind':'visual_rgbd_door'}],self.capture(-1,y=2),'view-1')
        m.track_pose((.7,2,0),self.grid,self.meta)
        self.assertEqual(m.portals[0]['observed_crossings'],0)

    def test_geometric_partition_does_not_fabricate_visual_doors(self):
        m=SemanticMemory();self.add(m,-3);m.update_partition(self.grid,self.meta)
        self.assertEqual(m.portals,[])

    def test_depth_of_scene_behind_open_door_is_not_used_as_door_position(self):
        depth=np.full((120,160),5.,dtype=float)
        depth[:,28:37]=2.;depth[:,124:133]=2.
        k=np.array([[120.,0,80],[0,120.,60],[0,0,1]])
        optical=np.array([[0,0,1,0],[-1,0,0,0],[0,-1,0,1.2],[0,0,0,1.]])
        door=visual_door_geometry({'bbox':[.2,.05,.8,.95],'state':'open'},depth,k,optical)
        self.assertIsNotNone(door);self.assertAlmostEqual(door['x'],2.)
        self.assertAlmostEqual(door['width_m'],1.6,delta=.15)
        depth[:]=np.nan;self.assertIsNone(visual_door_geometry({'bbox':[.2,.05,.8,.95]},depth,k,optical))

    def test_pose_graph_correction_rotates_semantic_positions_without_changing_ids(self):
        anchor={'id':7,'pose':{'x':0,'y':0,'yaw':0},'capture_pose':{'x':1,'y':0,'yaw':0}}
        m=SemanticMemory();capture=self.capture(1);capture['slam_anchor']=anchor
        m.add(capture,{'room_type':'corredor','description':'Corredor','visible_labels':[]},[],'YWJj','v',1,lambda a,b:True)
        m.apply_pose_graph({7:{'x':10,'y':2,'yaw':math.pi/2}})
        pose=m.keyframes[0]['pose'];self.assertAlmostEqual(pose['x'],10);self.assertAlmostEqual(pose['y'],3)
        self.assertEqual(m.keyframes[0]['id'],'view-1')
        m.apply_pose_graph({7:{'x':10,'y':2,'yaw':math.pi/2}})
        self.assertAlmostEqual(m.keyframes[0]['pose']['y'],3)  # correction is not cumulative

    def test_investigation_goal_stays_in_current_room(self):
        labels=partition_rooms(self.grid,self.meta)
        label=label_at(labels,self.meta,(-3,0))
        goal,_=choose_viewpoint(self.grid,self.meta,(-3,0,0),room_mask=labels==label)
        self.assertIsNotNone(goal);self.assertEqual(label_at(labels,self.meta,(goal['x'],goal['y'])),label)

    def test_inspection_faces_connection_while_remaining_on_entry_side(self):
        labels=partition_rooms(self.grid,self.meta)
        goal=choose_door_inspection(self.grid,self.meta,(-4,0,0),labels)
        self.assertIsNotNone(goal);self.assertLess(goal['x'],0)
        self.assertAlmostEqual(goal['yaw'],0,delta=.1)

    def test_entry_exit_metadata_survives_regrouping_and_reverse_door_view(self):
        m=SemanticMemory();self.add(m,-3);self.add(m,3);m.update_partition(self.grid,self.meta)
        door={'x':0,'y':0,'yaw':0,'width_m':1.2,'kind':'visual_rgbd_door','state':'open'}
        m.register_doors([door],self.capture(-1),'view-1');m.update_partition(self.grid,self.meta)
        m.track_pose((-.7,0,0),self.grid,self.meta);m.track_pose((.7,0,0),self.grid,self.meta)
        target=m.reserve(self.capture(.9));self.add(m,1,region=target);m.update_partition(self.grid,self.meta)
        room=next(r for r in m.regions if r['id']==target)
        self.assertIn('portal-1',room['entry_portal_ids'])
        m.register_doors([{**door,'yaw':math.pi}],self.capture(1,yaw=math.pi),'view-3')
        self.assertEqual(len(m.portals),1)

    def test_blank_wall_view_does_not_erase_existing_multi_view_place_summary(self):
        m=SemanticMemory()
        for x in (-3,-2.3,-1.6):self.add(m,x,room='desconhecido')
        request=m.summary_input('region-1')
        self.assertTrue(m.apply_summary(request,{'room_type':'laboratorio','name':'Laboratório',
            'description':'Síntese de múltiplas vistas','evidence_ids':['view-1','view-2'],
            'evidence_sufficient':True,'exploration_action':'allow_exit'},'llm'))
        self.add(m,-1,room='desconhecido');self.add(m,-.3,room='desconhecido')
        self.assertEqual(m.regions[0]['room_type'],'laboratorio')
        self.assertEqual(m.regions[0]['status'],'llm_multi_view_hypothesis')
        self.assertFalse(m.investigating)

    def test_object_through_door_belongs_to_object_room_not_camera_room(self):
        self.grid[40,90]=100
        labels=partition_rooms(self.grid,self.meta)
        result=object_place_label(labels,self.meta,(3.05,.05),self.capture(-3))
        self.assertEqual(result,label_at(labels,self.meta,(2.5,0)))
        self.assertNotEqual(result,label_at(labels,self.meta,(-3,0)))

if __name__=='__main__':unittest.main()
