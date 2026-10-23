import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/smartwheelchair/scripts"))
from nara_mapping import RGBDMap, project_pixels


class RGBDMappingTest(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
