import unittest
import numpy as np
from modules.line_reference_evaluation import compare_paths,evaluate_references


class ReferenceTests(unittest.TestCase):
    def test_identical_line_and_reverse(self):
        ref=[[0,0],[50,0],[100,0]]
        result=compare_paths(ref[::-1],ref,100)
        self.assertAlmostEqual(result['mean_distance_palm_widths'],0)
        self.assertEqual(result['reference_span_covered'],1)
        self.assertEqual(result['endpoint_error_palm_widths'],0)

    def test_known_parallel_displacement(self):
        r=compare_paths([[0,10],[100,10]],[[0,0],[100,0]],100)
        self.assertAlmostEqual(r['mean_distance_palm_widths'],.1)
        self.assertEqual(r['predicted_span_within_tolerance'],0)

    def test_partial_trace_is_not_full_coverage(self):
        r=compare_paths([[0,0],[50,0]],[[0,0],[100,0]],100)
        self.assertEqual(r['predicted_span_within_tolerance'],1)
        self.assertLess(r['reference_span_covered'],.55)
        self.assertEqual(r['predicted_to_reference_length_ratio'],.5)

    def test_scale_and_duplicate_vertex_invariance(self):
        a=compare_paths([[0,0],[100,0]],[[0,0],[0,0],[100,0]],100)
        b=compare_paths([[0,0],[300,0]],[[0,0],[300,0]],300)
        for key in a:self.assertAlmostEqual(a[key],b[key],places=12)

    def data(self,status='provisional_ai'):
        refs=[{'file':'sample.jpg','sha256':'abc','palm_width_px':100,'coordinate_space':'test-pixel-frame',
               'lines':{'kepala':{'status':status,'xy':[[0,0],[100,0]]}}}]
        preds={'sample.jpg':{'sha256':'abc','coordinate_space':'test-pixel-frame',
                            'paths':{'kepala':{'source_xy':[[0,0],[100,0]]}}}}
        return refs,preds

    def test_provisional_is_excluded_by_default(self):
        r=evaluate_references(*self.data())
        self.assertEqual(r['excluded'],1)
        self.assertEqual(r['compared'],0)

    def test_debug_comparison_not_counted_as_reviewed(self):
        r=evaluate_references(*self.data(),include_provisional=True)
        self.assertEqual(r['compared'],1)
        self.assertEqual(r['reviewed_comparisons'],0)

    def test_verified_requires_provenance(self):
        with self.assertRaises(ValueError):evaluate_references(*self.data('verified'))

    def test_source_mismatch_is_rejected(self):
        refs,preds=self.data();preds['sample.jpg']['sha256']='different'
        with self.assertRaises(ValueError):evaluate_references(refs,preds)

    def test_same_image_in_different_coordinate_frame_is_rejected(self):
        refs,preds=self.data();preds['sample.jpg']['coordinate_space']='different-crop'
        with self.assertRaises(ValueError):evaluate_references(refs,preds)

    def test_missing_prediction_and_unassessable_are_distinct(self):
        refs,_=self.data()
        self.assertEqual(evaluate_references(refs,{},True)['rows'][0]['status'],'prediction_unavailable')
        refs[0]['lines']['kepala']['status']='unassessable'
        self.assertEqual(evaluate_references(refs,{},True)['rows'][0]['status'],'excluded')

    def test_degenerate_and_nonfinite_rejected(self):
        for line in ([[0,0],[0,0]],[[0,0],[np.nan,0]]):
            with self.assertRaises(ValueError):compare_paths(line,[[0,0],[100,0]],100)

if __name__=='__main__':unittest.main()
