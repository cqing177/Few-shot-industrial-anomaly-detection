import unittest
from unittest.mock import patch
import cv2
import numpy as np
from alignment import align_reference,ECCGPUDetector


class AlignmentTests(unittest.TestCase):
    def images(self):
        image=np.zeros((224,252,3),np.float32)+.1
        cv2.circle(image,(80,90),35,(.8,.6,.3),-1)
        cv2.rectangle(image,(145,130),(205,180),(.4,.7,.9),-1)
        cv2.circle(image,(155,45),15,(.6,.3,.8),-1)
        transform=cv2.getRotationMatrix2D((126,112),3,1)
        transform[:,2]+=np.array([5,-4])
        query=cv2.warpAffine(image,transform,(252,224),borderMode=cv2.BORDER_REFLECT_101)
        return query,image

    def test_transform_direction_and_improvement(self):
        query,ref=self.images(); original=query.copy()
        aligned,info=align_reference(query,ref)
        self.assertEqual(info['status'],'aligned')
        self.assertLess(np.abs(query-aligned).mean(),np.abs(query-ref).mean()*.2)
        np.testing.assert_array_equal(query,original)
        self.assertEqual(aligned.shape,query.shape)

    def test_identity_and_nonconvergence(self):
        query,ref=self.images()
        same,info=align_reference(ref,ref)
        np.testing.assert_array_equal(same,ref)
        self.assertEqual(info['status'],'identity')
        with patch('alignment.cv2.findTransformECC',side_effect=cv2.error('forced')):
            fallback,info=align_reference(query,ref)
        np.testing.assert_array_equal(fallback,ref)
        self.assertEqual(info['reason'],'ecc_nonconvergence')

    def test_extreme_motion_fallback(self):
        query,ref=self.images()
        with patch('alignment.cv2.findTransformECC',return_value=(.9,np.array([[1,0,100],[0,1,0]],np.float32))):
            fallback,info=align_reference(query,ref)
        np.testing.assert_array_equal(fallback,ref)
        self.assertEqual(info['reason'],'motion_bounds')

    def test_gpu_and_local_defect(self):
        query,ref=self.images()
        detector=ECCGPUDetector([ref])
        clean=detector(query)[1]
        query[80:100,75:95]=0
        amap,score,idx=detector(query)
        self.assertGreater(score,clean)
        self.assertTrue(np.isfinite(amap).all())
        self.assertEqual(idx,0)


if __name__=='__main__': unittest.main()
