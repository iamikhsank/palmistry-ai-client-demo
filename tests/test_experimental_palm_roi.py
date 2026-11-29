import unittest
import numpy as np
from modules.experimental_palm_roi import prepare_palm_roi, restore_source_points, analyze_palm_roi


def landmarks():
    p = np.full((21,2), .5)
    p[[0,1,5,9,13,17]] = [[.5,.85],[.3,.65],[.3,.4],[.43,.35],[.57,.35],[.7,.4]]
    return p


class PalmRoiTests(unittest.TestCase):
    def test_roundtrip_and_palm_magnification(self):
        source = np.zeros((800,600,3),np.uint8)
        p = landmarks()
        roi, transformed, mapping = prepare_palm_roi(source,p)
        restored = restore_source_points(transformed*511,mapping)
        np.testing.assert_allclose(restored,p*[599,799],atol=1e-10)
        self.assertEqual(roi.shape,(512,512,3))
        self.assertGreater(np.ptp(transformed[[0,5,17],0]),np.ptp(p[[0,5,17],0]))

    def test_tracing_grid_roundtrip(self):
        _, transformed, mapping = prepare_palm_roi(np.zeros((800,600,3),np.uint8),landmarks())
        restored = restore_source_points(transformed*255,mapping,path_size=256)
        np.testing.assert_allclose(restored,landmarks()*[599,799],atol=1e-10)

    def test_uniform_palm_does_not_invent_paths(self):
        result = analyze_palm_roi(np.full((512,512,3),128,np.uint8),landmarks())
        self.assertEqual(result['status'],'insufficient_signal')
        self.assertEqual(result['zones'],{})

    def test_clipped_palm_rejected(self):
        p = landmarks(); p[0,1] = 1.1
        with self.assertRaises(ValueError):
            prepare_palm_roi(np.zeros((512,512,3),np.uint8),p)

    def test_low_resolution_palm_rejected(self):
        with self.assertRaises(ValueError):
            prepare_palm_roi(np.zeros((512,512,3),np.uint8),landmarks()*.01+.5)

    def test_nonfinite_pixels_rejected(self):
        with self.assertRaises(ValueError):
            prepare_palm_roi(np.full((512,512,3),np.nan),landmarks())


if __name__ == '__main__':
    unittest.main()
