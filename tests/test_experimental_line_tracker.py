import unittest
import numpy as np
from modules.experimental_line_tracker import smooth_path, canonical_palm, track_main_lines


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


if __name__=='__main__':
    unittest.main()
