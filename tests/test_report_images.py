import unittest
import base64,io,re
from PIL import Image
from modules.report_images import image_markup,path_crop


class ReportImageTests(unittest.TestCase):
    def test_embedded_image_is_decodable_and_keeps_aspect(self):
        original=Image.new('RGB',(200,400),(10,20,30))
        markup=image_markup(original,'Foto asli')
        payload=re.search('base64,([^\"]+)',markup).group(1)
        decoded=Image.open(io.BytesIO(base64.b64decode(payload)))
        self.assertEqual(decoded.size,(200,400))
        self.assertIn('alt="Foto asli"',markup)
        self.assertNotIn('/media/',markup)
        self.assertEqual(original.size,(200,400))

    def test_caption_cannot_inject_html(self):
        markup=image_markup(Image.new('RGB',(10,10)),'<script>"x"</script>')
        self.assertNotIn('<script>',markup)
        self.assertIn('&lt;script&gt;',markup)

    def test_crop_uses_source_coordinates_and_clamps_edges(self):
        photo=Image.new('RGB',(100,200))
        self.assertEqual(path_crop(photo,[[0,0],[20,40]],10).size,(31,51))
        self.assertEqual(photo.size,(100,200))

    def test_invalid_crop_does_not_produce_blank_image(self):
        with self.assertRaises(ValueError):
            path_crop(Image.new('RGB',(100,200)),[[300,300],[400,400]])

