import unittest
import numpy as np
from modules.experimental_line_tracker import smooth_path, canonical_palm, track_main_lines, scale_agreement


class TrackerTests(unittest.TestCase):
    def test_blank_and_noise_abstain(self):
        for score in (np.zeros((50,80)),np.full((50,80),.1)):
            self.assertIsNone(smooth_path(score,np.ones_like(score,bool)))

    def test_follows_curved_signal_with_small_gap(self):
        score=np.zeros((50,80))
        y=np.round(20+5*np.sin(np.arange(80)/20)).astype(int)
        score[y,np.arange(80)]=1
        score[:,35:38]=0
        found=smooth_path(score,np.ones_like(score,bool))
        self.assertIsNotNone(found)
        self.assertLess(np.mean(abs(found['xy'][:,1]-y)),.2)

    def test_long_gap_not_fabricated(self):
        score=np.zeros((50,80)); score[20,:]=1; score[:,30:45]=0
        self.assertIsNone(smooth_path(score,np.ones_like(score,bool)))

    def test_weak_endpoints_are_excluded_from_length(self):
        score=np.zeros((50,100)); score[20,5:95]=1
        found=smooth_path(score,np.ones_like(score,bool))
        self.assertIsNotNone(found)
        self.assertEqual(found['xy'][0,0],5)
        self.assertEqual(found['xy'][-1,0],94)
        self.assertEqual(found['trimmed_endpoint_samples'],10)
        self.assertEqual(found['unsupported_samples'],0)

    def test_small_internal_gap_remains_explicit(self):
        score=np.zeros((50,100)); score[20,:]=1; score[:,40:43]=0
        found=smooth_path(score,np.ones_like(score,bool))
        self.assertEqual(found['unsupported_samples'],3)

    def test_scale_agreement_handles_different_endpoints(self):
        paths=[np.column_stack((np.arange(a,b),np.arange(a,b)*.2))
               for a,b in [(0,100),(2,98),(3,97)]]
        self.assertTrue(scale_agreement(paths,1))

    def test_scale_agreement_rejects_different_tracks(self):
        p=np.column_stack((np.arange(100),np.zeros(100)))
        self.assertFalse(scale_agreement([p,p,p+[0,12]],3))

    def test_scale_agreement_rejects_small_shared_span(self):
        p=np.column_stack((np.arange(100),np.zeros(100)))
        self.assertFalse(scale_agreement([p,p,p[20:80]],3))

    def test_scale_agreement_rejects_nonfinite_coordinates(self):
        p=np.column_stack((np.arange(100),np.zeros(100)))
        bad=p.copy(); bad[5,1]=np.nan
        with self.assertRaises(ValueError):
            scale_agreement([p,p,bad],3)

    def test_invalid_mask_blocks_shortcut(self):
        score=np.zeros((50,80)); score[20,:]=1
        mask=np.ones_like(score,bool); mask[:,40]=False
        self.assertIsNone(smooth_path(score,mask))

    def test_trims_mask_edges_preserving_coordinates(self):
        score=np.zeros((50,80)); score[20,:]=1
        mask=np.ones_like(score,bool); mask[:,:5]=False; mask[:,76:]=False
        found=smooth_path(score,mask)
        self.assertEqual(found['xy'][0,0],5)
        self.assertEqual(found['xy'][-1,0],75)

    def test_tiny_visible_fraction_abstains(self):
        score=np.ones((50,80)); mask=np.zeros_like(score,bool); mask[:,30:40]=True
        self.assertIsNone(smooth_path(score,mask))

    def test_invalid_response_rejected(self):
        with self.assertRaises(ValueError):
            smooth_path(np.full((50,80),np.nan),np.ones((50,80),bool))

    def test_uniform_hand_and_mirror_coordinates(self):
        marks=np.full((21,2),.5)
        marks[[0,1,5,9,13,17]]=[[.5,.9],[.2,.65],[.2,.25],[.4,.2],[.6,.2],[.8,.25]]
        image=np.full((512,512,3),128,np.uint8)
        self.assertEqual(track_main_lines(image,marks)['paths'],{})
        a,mask_a,_=canonical_palm(image,marks)
        mirrored=marks.copy(); mirrored[:,0]=1-mirrored[:,0]
        b,mask_b,_=canonical_palm(image[:,::-1],mirrored)
        np.testing.assert_allclose(a,b)
        self.assertGreater((mask_a&mask_b).sum()/(mask_a|mask_b).sum(),.98)

    def test_dense_random_texture_does_not_become_a_main_line(self):
        marks=np.full((21,2),.5)
        marks[[0,1,5,9,13,17]]=[[.5,.9],[.2,.65],[.2,.25],[.4,.2],[.6,.2],[.8,.25]]
        for seed in range(5):
            image=np.random.default_rng(seed).integers(80,180,(512,512,3),dtype=np.uint8)
            with self.subTest(seed=seed):
                self.assertEqual(track_main_lines(image,marks)['paths'],{})

    def test_canonical_coordinates_survive_quarter_turn(self):
        marks=np.full((21,2),.5)
        marks[[0,1,5,9,13,17]]=[[.5,.9],[.2,.65],[.2,.25],[.4,.2],[.6,.2],[.8,.25]]
        yy,xx=np.mgrid[:512,:512]
        image=np.stack([xx%256,yy%256,(xx+yy)%256],axis=2).astype(np.uint8)
        rotated_marks=np.column_stack((marks[:,1],1-marks[:,0]))
        a,mask_a,_=canonical_palm(image,marks)
        b,mask_b,_=canonical_palm(np.rot90(image),rotated_marks)
        np.testing.assert_allclose(a,b,atol=1e-8)
        self.assertGreater((mask_a&mask_b).sum()/(mask_a|mask_b).sum(),.98)


if __name__=='__main__':
    unittest.main()
