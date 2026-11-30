import unittest
import numpy as np
from PIL import Image, ImageDraw
from modules.experimental_crease_segments import trace_crease_segments,thin,skeleton_paths,describe_crease_segments

class CreaseTests(unittest.TestCase):
    def marks(self):
        m=np.full((21,2),.5)
        m[[0,1,5,9,13,17]]=[[.5,.9],[.15,.65],[.2,.2],[.4,.2],[.6,.2],[.8,.2]]
        return m

    def test_blank_palm_returns_no_segments(self):
        self.assertEqual(trace_crease_segments(np.full((512,512,3),180,np.uint8),self.marks()),[])

    def test_distinct_creases_have_finite_measured_segments(self):
        photo=Image.new('RGB',(512,512),(190,170,150));draw=ImageDraw.Draw(photo)
        for y in (180,240,300):draw.line([(145,y),(330,y+20)],fill=(60,50,40),width=4)
        segments=trace_crease_segments(np.asarray(photo),self.marks())
        self.assertGreaterEqual(len(segments),3)
        for s in segments:
            self.assertGreaterEqual(s['length_palm_widths'],.12)
            self.assertTrue(np.isfinite(s['source_xy']).all())
            self.assertTrue(((s['source_xy']>=0)&(s['source_xy']<=511)).all())
        self.assertIn('panjang segmen',describe_crease_segments(segments))

    def test_unconnected_lines_are_never_joined(self):
        mask=np.zeros((40,50),bool);mask[10,2:20]=1;mask[30,25:48]=1
        paths=skeleton_paths(thin(mask))
        self.assertEqual(len(paths),2)
        self.assertTrue(all(np.ptp(p[:,1])==0 for p in paths))

    def test_junctions_split_instead_of_assuming_branch_identity(self):
        mask=np.zeros((40,40),bool);mask[20,3:37]=1;mask[3:21,20]=1
        paths=skeleton_paths(thin(mask))
        self.assertGreaterEqual(len(paths),3)
        self.assertTrue(all(len(p)<40 for p in paths))
