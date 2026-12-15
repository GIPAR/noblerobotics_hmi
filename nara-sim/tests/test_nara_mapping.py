import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/smartwheelchair/scripts"))
from nara_mapping import RGBDMap, project_pixels


class RGBDMappingTest(unittest.TestCase):
    def test_inventory_beyond_twelve_proposals_is_not_silently_truncated(self):
        mapping=RGBDMap();depth=np.full((160,160),2.)
        k=np.array([[100.,0,80],[0,100.,80],[0,0,1.]])
        proposals=[{'label':f'classe_{i}',
            'bbox':[.01+(i%7)*.14,.05+(i//7)*.45,.12+(i%7)*.14,.4+(i//7)*.45]} for i in range(14)]
        added=mapping.add_proposals(proposals,depth,k,np.eye(4),'test','map',1.)
        self.assertEqual(len(added),14)
        self.assertTrue(all(o['semantic_status']=='vlm_proposal' for o in added))

    def test_human_review_does_not_authorize_accessibility(self):
        mapper = RGBDMap()
        mapper.objects = [{"id": "object-1", "label": "rampa", "accessibility": "unknown", "semantic_status": "vlm_proposal"}]
        self.assertTrue(mapper.review("object-1", "human_confirmed", "painel"))
        self.assertEqual(mapper.objects[0]["label"], "painel")
        self.assertEqual(mapper.objects[0]["original_label"], "rampa")
        self.assertEqual(mapper.objects[0]["accessibility"], "unknown")
        self.assertFalse(mapper.review("missing", "human_rejected"))
        with self.assertRaises(ValueError):
            mapper.review("object-1", "approved_for_navigation")

    def setUp(self):
        self.k = np.array([[100.,0,10],[0,100,10],[0,0,1]])
        self.depth = np.full((20,20), 2.)
        self.rgb = np.full((20,20,3), 128, dtype=np.uint8)
        self.transform = np.eye(4)

    def test_metric_projection_uses_calibration_and_transform(self):
        self.transform[:3,3] = [1,2,3]
        result = project_pixels([10],[10],[2],self.k,self.transform)
        np.testing.assert_allclose(result, [[1,2,5]])

    def test_voxel_map_is_bounded_and_export_consistent(self):
        mapper=RGBDMap(voxel_m=.01,max_voxels=10,stride=1)
        mapper.fuse(self.rgb,self.depth,self.k,self.transform,"odom",1)
        data=mapper.snapshot(limit=4)
        self.assertEqual(data["voxel_count"],10)
        self.assertLessEqual(len(data["points"]),4)
        self.assertIn("element vertex 10",mapper.ply())

    def test_rejects_incompatible_frames(self):
        mapper=RGBDMap(stride=1)
        mapper.fuse(self.rgb,self.depth,self.k,self.transform,"odom",1)
        with self.assertRaises(ValueError):
            mapper.fuse(self.rgb,self.depth,self.k,self.transform,"map",2)

    def test_unknown_depth_creates_no_geometry(self):
        mapper=RGBDMap()
        self.depth[:]=np.nan
        self.assertEqual(mapper.fuse(self.rgb,self.depth,self.k,self.transform,"odom",1),0)
        self.assertEqual(mapper.snapshot()["voxel_count"],0)

    def test_semantics_are_proposals_and_not_accessibility_authorizations(self):
        mapper=RGBDMap()
        result=mapper.add_proposals([{"label":"mesa","bbox":[0,0,1,1]}],
                                   self.depth,self.k,self.transform,"test","odom",1)
        self.assertEqual(result[0]["z"],2.)
        self.assertEqual(result[0]["accessibility"],"unknown")
        self.assertEqual(result[0]["semantic_status"],"vlm_proposal")
        self.assertEqual(mapper.add_proposals([{"label":"mesa","bbox":[0,0,2,1]}],
                         self.depth,self.k,self.transform,"test","odom",1),[])

    def test_object_ids_are_monotonic_even_with_gaps_in_saved_ids(self):
        mapper = RGBDMap()
        mapper.objects = [{"id": "object-5", "label": "cadeira", "x": 10.0, "y": 10.0, "z": 0.5,
                           "frame_id": "odom", "semantic_status": "vlm_proposal"}]
        added = mapper.add_proposals([{"label": "mesa", "bbox": [0.1, 0.1, 0.9, 0.9]}],
                                     self.depth, self.k, self.transform, "test", "odom", 2.0)
        self.assertEqual(len(added), 1)
        self.assertEqual(added[0]["id"], "object-6")

    def test_best_overlapping_table_wins_regardless_of_storage_order(self):
        from unittest.mock import patch
        # Two overlapping tables: table-b shares nearly 100% of points with the
        # query while table-a only partially overlaps it.
        pts_a = np.array([[x, y, 0.8] for x in np.linspace(0.0, 1.0, 8) for y in np.linspace(0.0, 0.8, 6)])
        pts_b = np.array([[x, y, 0.8] for x in np.linspace(0.3, 1.3, 8) for y in np.linspace(0.0, 0.8, 6)])
        query = {'points': pts_b.tolist()}
        obj_a = {'id': 'object-1', 'label': 'mesa', 'x': 0.5, 'y': 0.4, 'z': 0.8,
                 'table_surface_evidence': [{'points': pts_a.tolist()}]}
        obj_b = {'id': 'object-2', 'label': 'mesa', 'x': 0.8, 'y': 0.4, 'z': 0.8,
                 'table_surface_evidence': [{'points': pts_b.tolist()}]}
        for ordered in ([obj_a, obj_b], [obj_b, obj_a]):
            mapper = RGBDMap()
            mapper.objects = list(ordered)
            matched = mapper.find_correspondence('mesa', [0.8, 0.4, 0.8], surface=query)
            self.assertEqual(matched['id'], 'object-2')

    def test_narrow_corridor_separated_by_confirmed_portal_keeps_distinct_partition(self):
        from nara_place_geometry import partition_rooms, label_at

        meta = {'origin': [-5.0, -4.0], 'resolution': 0.1, 'frame_id': 'map'}
        grid = np.full((80, 100), 100, dtype=np.int16)
        # Left wide room: x in [-4.0, 0.0], y in [-2.0, 2.0] (4 m x 4 m)
        grid[20:60, 10:50] = 0
        # Right narrow corridor: x in [0.0, 4.0], y in [-0.65, 0.65] (1.3 m wide)
        grid[33:47, 50:90] = 0
        # Confirmed portal at x=0.0, y=0.0, yaw=0.0 separating room and corridor.
        portal = {'x': 0.0, 'y': 0.0, 'yaw': 0.0, 'width_m': 1.2,
                  'kind': 'visual_rgbd_door', 'tracking_status': 'confirmed'}
        labels = partition_rooms(grid, meta, portals=[portal])
        room_label = label_at(labels, meta, (-2.0, 0.0))
        corridor_label = label_at(labels, meta, (2.0, 0.0))
        self.assertGreater(room_label, 0)
        self.assertGreater(corridor_label, 0)
        self.assertNotEqual(room_label, corridor_label)


if __name__ == "__main__":
    unittest.main()
