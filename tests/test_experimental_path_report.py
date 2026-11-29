import unittest
import numpy as np
from modules.experimental_path_report import segment_measurements,describe_tracked_paths,describe_direction


class PathReportTests(unittest.TestCase):
    def test_weak_gap_does_not_count_as_visible_length(self):
        points=np.column_stack((np.arange(7)*10,np.zeros(7)))
        support=[True,True,True,False,True,True,True]
        result=segment_measurements(points,100,support)
        self.assertAlmostEqual(result['segment_length_palm_widths'],.6)
        self.assertAlmostEqual(result['supported_length_palm_widths'],.4)
        self.assertAlmostEqual(result['weak_signal_span_palm_widths'],.2)
        scaled=segment_measurements(points*3,300,support)
        self.assertEqual(result,scaled)

    def test_unknown_support_not_assumed_visible(self):
        result=segment_measurements([[0,0],[10,0],[20,0]],100)
        self.assertNotIn('supported_length_palm_widths',result)

    def test_invalid_support_cannot_change_measurements(self):
        for support in ([True], [1,0,1], [True,np.nan,True]):
            with self.subTest(support=support),self.assertRaises(ValueError):
                segment_measurements([[0,0],[10,0],[20,0]],100,support)

    def test_gap_length_narrative_matches_known_geometry(self):
        points=np.column_stack((np.arange(7)*10,np.zeros(7)))
        geometry=segment_measurements(points,100,[True,True,True,False,True,True,True])
        item={'length_palm_widths':.6,'start_palm':[.2,.4],'end_palm':[.8,.4],
              'measurements':geometry,'unsupported_samples':1}
        report=describe_tracked_paths('kiri',{'kepala':item})
        self.assertIn('mencakup 0.40 kali',report)
        self.assertIn('sekitar 0.20 kali, melintasi',report)
        item['length_palm_widths']=.9
        with self.assertRaises(ValueError):
            describe_tracked_paths('kiri',{'kepala':item})

    def test_direction_uses_palm_axes(self):
        self.assertIn('kelingking',describe_direction([.2,.4],[.8,.4]))
        self.assertIn('telunjuk',describe_direction([.8,.4],[.2,.4]))
        self.assertIn('pergelangan',describe_direction([.2,.4],[.2,.8]))
        self.assertIn('pangkal jari',describe_direction([.2,.8],[.2,.4]))

    def test_diagonal_and_close_endpoints(self):
        self.assertIn('sekaligus',describe_direction([.2,.4],[.8,.8]))
        self.assertIn('berdekatan',describe_direction([.2,.4],[.21,.41]))

    def test_nonfinite_direction_rejected(self):
        with self.assertRaises(ValueError):
            describe_direction([0,0],[np.nan,1])

    def test_conclusion_compares_only_measured_segments(self):
        def item(length):
            return {'length_palm_widths':length,'start_palm':[.2,.4],'end_palm':[.8,.6]}
        report=describe_tracked_paths('kiri',{'kepala':item(.9),'asmara':item(.6)})
        self.assertIn('panjang terbesar terdapat pada zona kepala, sekitar 0.90',report)
        self.assertNotIn('zona kehidupan',report)
        self.assertIn('bukan ukuran dalam sentimeter',report)

    def test_geometry_details_are_derived_from_measurement(self):
        measurements=segment_measurements([[0,0],[30,20],[60,0]],100)
        report=describe_tracked_paths('kanan',{'kepala':{
            'length_palm_widths':measurements['segment_length_palm_widths'],
            'start_palm':[.2,.4],'end_palm':[.8,.4],'measurements':measurements}})
        self.assertIn('batas segmen sekitar 0.60',report)
        self.assertIn('sekitar 0.20 kali',report)

    def test_known_length_and_scale_invariance(self):
        p=np.array([[0,0],[30,0],[60,0]],float)
        a=segment_measurements(p,100)
        b=segment_measurements(p*3,300)
        self.assertEqual(a,b)
        self.assertAlmostEqual(a['segment_length_palm_widths'],.6)
        self.assertEqual(a['shape'],'relatif lurus')

    def test_curve_departure(self):
        p=np.array([[0,0],[30,20],[60,0]],float)
        self.assertEqual(segment_measurements(p,100)['shape'],'melengkung')

    def test_degenerate_rejected(self):
        with self.assertRaises(ValueError):
            segment_measurements(np.zeros((3,2)),100)

    def test_missing_lines_are_not_filled(self):
        report=describe_tracked_paths('kanan',{'kepala':{'length_palm_widths':.8,
            'start_palm':[.2,.4],'end_palm':[.7,.6],
            'measurements':{'shape':'melengkung'}}})
        self.assertIn('0.80',report)
        self.assertIn('melengkung',report)
        self.assertNotIn('Zona garis kehidupan:',report)
        self.assertNotIn('usia 30',report)
        self.assertIn('bukan keseluruhan garis',report)

    def test_no_paths_no_conclusion_claim(self):
        self.assertIn('Belum tersedia segmen',describe_tracked_paths('kiri',{}))

    def test_nan_evidence_rejected(self):
        with self.assertRaises(ValueError):
            describe_tracked_paths('kiri',{'asmara':{'length_palm_widths':1,
                'start_palm':[float('nan'),0],'end_palm':[1,1]}})

    def test_short_gap_is_not_reported_as_continuous_line(self):
        item={'length_palm_widths':.8,'start_palm':[.2,.4],
              'end_palm':[.7,.6],'unsupported_samples':3}
        self.assertIn('sela pendek',describe_tracked_paths('kiri',{'kepala':item}))
        item['unsupported_samples']=0
        self.assertNotIn('sela pendek',describe_tracked_paths('kiri',{'kepala':item}))
