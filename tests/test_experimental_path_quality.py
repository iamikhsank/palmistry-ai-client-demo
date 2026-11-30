import unittest
import numpy as np
from modules.experimental_path_quality import reject_shared_tracks,reject_unreliable_tracks


class PathQualityTests(unittest.TestCase):
    def test_ambiguous_candidate_cannot_release_colliding_label(self):
        p={'head':{'source_xy':np.array([[0,50],[50,50],[100,50]]),
                   'ambiguity_check':{'ambiguous':True}},
           'heart':{'source_xy':np.array([[0,51],[50,51],[100,51]]),
                    'ambiguity_check':{'ambiguous':False}}}
        for ordered in (p,dict(reversed(list(p.items())))):
            kept,rejected=reject_unreliable_tracks(ordered,100)
            self.assertEqual(kept,{})
            self.assertEqual(set(rejected),set(p))

    def test_unrelated_unique_track_survives_ambiguous_neighbor(self):
        p={'a':{'source_xy':np.array([[0,10],[50,10],[100,10]]),
                'ambiguity_check':{'ambiguous':True}},
           'b':{'source_xy':np.array([[0,80],[50,80],[100,80]])}}
        kept,rejected=reject_unreliable_tracks(p,100)
        self.assertEqual(set(kept),{'b'})
        self.assertEqual(rejected,{'a':'competing_similarly_strong_track'})

    def test_crossing_is_not_shared_track(self):
        p={'head':{'source_xy':np.array([[0,50],[50,50],[100,50]])},
           'life':{'source_xy':np.array([[50,0],[50,50],[50,100]])}}
        kept,rejected=reject_shared_tracks(p,100)
        self.assertEqual(len(kept),2)
        self.assertEqual(rejected,{})

    def test_same_track_rejects_both_labels(self):
        p={'head':{'source_xy':np.array([[0,50],[50,50],[100,50]])},
           'heart':{'source_xy':np.array([[0,51],[50,51],[100,51]])}}
        kept,rejected=reject_shared_tracks(p,100)
        self.assertEqual(kept,{})
        self.assertEqual(set(rejected),set(p))

    def test_partial_overlap_and_sampling_density(self):
        p={'a':{'source_xy':np.array([[0,50],[50,50],[100,50]])},
           'b':{'source_xy':np.column_stack((np.linspace(60,100,99),np.full(99,50)))}}
        self.assertEqual(reject_shared_tracks(p,100)[0],{})

    def test_invalid_width_rejected(self):
        with self.assertRaises(ValueError):
            reject_shared_tracks({},float('nan'))
