import unittest
import numpy as np
from PIL import Image,ImageDraw
from modules.line_visualization import enhance_line_views,draw_supported_paths,palm_bounds


class LineVisualizationTests(unittest.TestCase):
    def test_zero_strength_keeps_grayscale_and_background_is_not_enhanced(self):
        pixels=np.tile(np.arange(128,dtype=np.uint8),(128,1))+60
        pixels[40:80,63:67]=20
        image=Image.fromarray(pixels)
        mask=np.zeros((128,128),bool);mask[20:100,20:100]=True
        plain=np.asarray(enhance_line_views(image,mask,strength=0)['monochrome'])
        enhanced=np.asarray(enhance_line_views(image,mask,strength=1)['monochrome'])
        np.testing.assert_array_equal(plain,pixels)
        np.testing.assert_array_equal(enhanced[~mask],pixels[~mask])
        self.assertTrue(np.any(enhanced[mask]!=plain[mask]))

    def test_invalid_strength_rejected(self):
        for strength in (-.1,1.1,float('nan')):
            with self.assertRaises(ValueError):
                enhance_line_views(Image.new('RGB',(128,128)),strength=strength)

    def test_palm_bounds_preserve_xy_order(self):
        mask=np.zeros((120,100),bool);mask[10:90,20:70]=True
        self.assertEqual(palm_bounds(mask),[[20,10],[69,89]])
        with self.assertRaises(ValueError):palm_bounds(np.zeros((120,100),bool))

    def test_views_preserve_coordinates_and_source(self):
        source=Image.new('RGB',(128,128),(160,130,100))
        draw=ImageDraw.Draw(source);draw.line([(15,65),(65,35),(110,70)],fill=(30,20,10),width=4)
        before=np.asarray(source).copy()
        views=enhance_line_views(source)
        for image in views.values():
            self.assertEqual(image.size,source.size)
            self.assertEqual(image.mode,'L')
        self.assertGreater(np.asarray(views['ridge'])[65,15],np.asarray(views['ridge'])[10,10])
        np.testing.assert_array_equal(before,np.asarray(source))

    def test_flat_photo_does_not_invent_ridges(self):
        views=enhance_line_views(Image.new('RGB',(128,128),(120,120,120)))
        self.assertEqual(np.asarray(views['ridge']).max(),0)
        self.assertEqual(np.ptp(np.asarray(views['monochrome'])),0)

    def test_ridge_map_excludes_background(self):
        pixels=np.random.default_rng(4).integers(0,255,(128,128,3),dtype=np.uint8)
        mask=np.zeros((128,128),bool);mask[30:90,30:90]=True
        result=np.asarray(enhance_line_views(Image.fromarray(pixels),mask)['ridge'])
        self.assertEqual(result[~mask].max(),0)
        self.assertGreater(result[mask].max(),0)

    def test_wrong_mask_shape_rejected(self):
        with self.assertRaises(ValueError):
            enhance_line_views(Image.new('RGB',(128,128)),np.zeros((20,20)))

    def test_monochrome_overlay_preserves_gap_and_alignment(self):
        original=Image.new('L',(100,100),120)
        paths={'kehidupan':{'source_xy':[[10,50],[30,50],[50,50],[70,50]],
                              'supported_samples':[True,True,False,True]}}
        marked=draw_supported_paths(original,paths)
        self.assertEqual(marked.getpixel((20,50)),(239,68,68))
        self.assertEqual(marked.getpixel((50,50)),(120,120,120))
        self.assertEqual(original.getpixel((20,50)),120)


