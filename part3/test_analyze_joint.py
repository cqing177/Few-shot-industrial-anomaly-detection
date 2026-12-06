"""CPU checks for scale-aware GT-to-patch diagnostic geometry."""
import unittest
import numpy as np
import analyze_joint_results as a


class GeometryTests(unittest.TestCase):
    def test_both_scales_and_orientations(self):
        self.assertEqual(a.geometry((123,150,3),(32,39)),(448,546))
        self.assertEqual(a.geometry((123,150,3),(48,58)),(672,819))
        self.assertEqual(a.geometry((150,123,3),(58,48)),(819,672))
        with self.assertRaises(ValueError): a.geometry((123,150,3),(48,57))

    def test_high_crop_can_exclude_a_gt_pixel_retained_at_low_scale(self):
        gt=np.zeros((123,150),bool);gt[40,149]=True
        results=[]
        for grid in ((32,39),(48,58)):
            values=np.ones(grid);keep=np.ones(grid,bool)
            results.append(a.vis.gt_stats(gt,values,keep,np.array([0]),(123,150,3)))
        self.assertEqual(results[0]['gt_in_crop_fraction'],1.)
        self.assertEqual(results[1]['gt_in_crop_fraction'],0.)
        self.assertEqual(results[0]['gt_overlap_patches'],1)
        self.assertEqual(results[1]['gt_overlap_patches'],0)

    def test_mask_exclusion_is_distinct_from_crop_exclusion(self):
        gt=np.zeros((123,150),bool);gt[40,40]=True
        grid=(48,58);values=np.zeros(grid);keep=np.zeros(grid,bool)
        result=a.vis.gt_stats(gt,values,keep,np.array([0]),(123,150,3))
        self.assertEqual(result['gt_in_crop_fraction'],1.)
        self.assertEqual(result['gt_pixel_keep_fraction'],0.)
        self.assertEqual(result['gt_kept_patches'],0)


if __name__=='__main__': unittest.main()
