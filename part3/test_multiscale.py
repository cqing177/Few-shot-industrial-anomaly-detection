"""CPU-only geometry/fusion tests; no model download, GPU, or data required."""
import unittest
import numpy as np
from multiscale import resize_hw, align_features, fuse_features, pack_memory_bank


class GeometryTests(unittest.TestCase):
    def test_resize_and_crop_are_distinct(self):
        self.assertEqual(resize_hw(1232,1500,448),(448,545))
        self.assertEqual(resize_hw(1232,1500,672),(672,818))
        self.assertEqual(resize_hw(1500,1232,448),(545,448))

    def test_identity_alignment(self):
        x=np.random.default_rng(3).normal(size=(32*38,4)).astype('float32')
        actual,_=align_features(x,(32,38),(32,38),(448,545),(448,545))
        np.testing.assert_allclose(actual,x,atol=2e-5)

    def test_original_coordinate_ramp_with_unequal_crops(self):
        # Analytic expected result in normalized ORIGINAL coordinates.
        low_resize=(448,545); high_resize=(672,818)
        ly,lx=np.meshgrid((np.arange(32)+.5)*14/448,(np.arange(38)+.5)*14/545,indexing='ij')
        f=np.stack([lx,ly],axis=-1).reshape(-1,2).astype('float32')
        actual,stats=align_features(f,(32,38),(48,58),low_resize,high_resize)
        hy,hx=np.meshgrid((np.arange(48)+.5)*14/672,(np.arange(58)+.5)*14/818,indexing='ij')
        expected=np.stack([np.clip(hx,lx.min(),lx.max()),np.clip(hy,ly.min(),ly.max())],axis=-1).reshape(-1,2)
        np.testing.assert_allclose(actual,expected,atol=2e-7)
        self.assertGreater(stats['outside_low_crop_fraction'],0)
        # Plain stretching of low grid onto high grid is NOT this transform.
        naive_x=(np.arange(58)+.5)/58*(38*14)/545
        self.assertGreater(abs(naive_x[28]-hx[0,28]),.005)

    def test_same_direction_fusion(self):
        x=np.array([[3.,4.],[1.,2.]],dtype='float32')
        y=fuse_features(x,7*x)
        np.testing.assert_allclose(y,x/np.linalg.norm(x,axis=1,keepdims=True),atol=1e-6)
        np.testing.assert_allclose(np.linalg.norm(y,axis=1),1.,atol=1e-6)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError): fuse_features(np.ones((1,2)),np.ones((2,2)))
        with self.assertRaises(ValueError): fuse_features(np.ones((1,2)),-np.ones((1,2)))
        with self.assertRaises(ValueError): align_features(np.ones((2,3)),(2,2),(3,3),(28,28),(42,42))

    def test_noncontiguous_features_work_with_faiss(self):
        import faiss
        rng=np.random.default_rng(9)
        low=np.asfortranarray(rng.normal(size=(8,4)).astype('float32'))
        high=np.asfortranarray(rng.normal(size=(8,4)).astype('float32'))
        self.assertFalse(low.flags.c_contiguous)
        fused=fuse_features(low,high)
        self.assertTrue(fused.flags.c_contiguous)
        # Check both fusion output and independently non-C reference features.
        bank=pack_memory_bank([fused,low])
        self.assertTrue(bank.flags.c_contiguous)
        self.assertEqual(bank.dtype,np.float32)
        np.testing.assert_array_equal(bank,np.concatenate([fused,low]))
        faiss.normalize_L2(bank)
        index=faiss.IndexFlatL2(4)
        index.add(bank)
        distances,_=index.search(bank,1)
        np.testing.assert_allclose(distances,0.,atol=1e-6)


if __name__=='__main__': unittest.main()
